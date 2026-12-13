import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:1_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:100 * 128]).view(100, 128)
downs = [l.mlp.down_proj for l in m.model.layers]; ST = [dict() for _ in downs]; MODE = {'m': None}
def mk(i):
    def hook(mod, a):
        h = a[0]; mm = MODE['m']
        if mm is None: return None
        hf = h.float(); kind, lv = mm
        keepn = max(1, int(round(hf.shape[-1] * (1 - lv)))); thr = hf.abs().topk(keepn, -1).values[..., -1:]; zero = hf.abs() < thr; out = hf.masked_fill(zero, 0.)
        if kind == 'calib':
            d = ST[i].setdefault(lv, dict(sa=0., na=0., sp=0., np_=0., sn=0., nn_=0.)); hz = hf * zero; pz, nz = zero & (hf >= 0), zero & (hf < 0)
            fl = lambda x: x.reshape(-1, x.shape[-1]).sum(0)
            d['sa'] += fl(hz); d['na'] += fl(zero.float()); d['sp'] += fl(hf * pz); d['np_'] += fl(pz.float()); d['sn'] += fl(hf * nz); d['nn_'] += fl(nz.float()); return None
        if kind == 'bias': out = torch.where(zero, ST[i][lv]['all'], out)
        if kind == 'bit': out = torch.where(zero, torch.where(hf >= 0, ST[i][lv]['mp'], ST[i][lv]['mn']), out)
        if kind.startswith('sk'):
            st_ = ST[i][lv]; out = torch.where(zero, st_['all'], out); sgn = torch.where(hf >= 0, 1., -1.) * zero
            a_ = (st_['mp'] + st_['mn']) / 2 - st_['all']; out = out + zero * a_      # constant part of the sign correction (free in practice)
            SK[i] = (sgn, int(kind[2:]), lv)
        return (out.to(h.dtype),) + tuple(a[1:])
    return hook
SK = [None] * len(downs); UV = {}
def mko(i):
    def ohook(mod, a, o):
        if SK[i] is None: return None
        sgn, r, lv = SK[i]; SK[i] = None; U, V = UV[(i, lv, r)]
        return o + ((sgn.to(V.dtype) @ V) @ U.T).to(o.dtype)
    return ohook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i)); d.register_forward_hook(mko(i))
for lv in (.5, .6, .7):
    MODE['m'] = ('calib', lv)
    for b in range(0, 40, 10): m(seqs[b:b + 10].cuda())
for i in range(len(downs)):
    for lv, d in ST[i].items(): d.update(all=d['sa'] / d['na'].clamp_min(1), mp=d['sp'] / d['np_'].clamp_min(1), mn=d['sn'] / d['nn_'].clamp_min(1))
MODE['m'] = None
ARC = pd.read_parquet(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test-*.parquet'))[0]); rows = [r for _, r in ARC.iterrows()]
def P(r):
    ch = r['choices']; msg = f"{r['question']}\n" + '\n'.join(f'{l}. {t}' for l, t in zip(ch['label'], ch['text'])) + "\nAnswer with the letter of the correct option only."
    try: s_ = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    except Exception: s_ = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, tokenize=False)
    return s_ + 'The answer is '
LT = [[tok.encode(l, add_special_tokens=False)[0] for l in r['choices']['label']] for r in rows]
for i, d in enumerate(downs):
    Wd = d.weight.float()
    for lv in (.5, .6, .7):
        b_ = (ST[i][lv]['mp'] - ST[i][lv]['mn']) / 2; M = Wd * b_[None]; U_, S_, Vh = torch.linalg.svd(M, full_matrices=False)
        for r in (16, 64, 256): UV[(i, lv, r)] = ((U_[:, :r] * S_[:r]).contiguous(), Vh[:r].T.contiguous())
EV = seqs[40:100]; LP0 = []; res = {}
CONDS = [None] + [(k, lv) for lv in (.5, .6, .7) for k in ('rtn', 'bias', 'bit', 'sk16', 'sk64', 'sk256')]
for c in CONDS:
    MODE['m'] = c; nm = 'clean' if c is None else f"{ {'rtn': 'zero', 'bias': 'mean', 'bit': 'bit'}.get(c[0], c[0]) }_s{c[1]}"; kl = 0.
    for j, b in enumerate(range(0, 60, 10)):
        lp = torch.log_softmax(m(EV[b:b + 10].cuda()).logits[:, 8:-1].float(), -1)
        if c is None: LP0.append(lp)
        else: kl += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean()) / 6
    corr = []
    for b in range(0, len(rows), 16):
        B = rows[b:b + 16]; enc = tok([P(r) for r in B], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda'); lg = m(**enc).logits[:, -1].float()
        for j, r in enumerate(B): corr.append(int(r['choices']['label'][int(lg[j, LT[b + j]].argmax())] == r['answerKey']))
    res[nm] = dict(KL=kl, arc=float(np.mean(corr)), corr=corr); print(nm, round(kl, 4), round(res[nm]['arc'], 4), flush=True)
rng = np.random.RandomState(0)
for sp in (.5, .6, .7):
    for a_ in ('bit', 'sk16', 'sk64', 'sk256'):
        d = np.array(res[f'{a_}_s{sp}']['corr']) - np.array(res[f'mean_s{sp}']['corr']); bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)]
        res[f's{sp}_{a_}_minus_mean'] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; print(f's{sp}', a_, '- mean', res[f's{sp}_{a_}_minus_mean'], flush=True)
json.dump(res, open(os.path.join(H, f'tk3_{TAG}.json'), 'w'), indent=1)
