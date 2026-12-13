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
        s = SC[i] / lv if SC[i] is not None else hf.abs().amax(-1, keepdim=True) / lv; z = torch.round(hf / s).clamp(-lv, lv); out = z * s; zero = z == 0
        if kind == 'calib':
            d = ST[i].setdefault(lv, dict(sa=0., na=0., sp=0., np_=0., sn=0., nn_=0.)); hz = hf * zero; pz, nz = zero & (hf >= 0), zero & (hf < 0)
            fl = lambda x: x.reshape(-1, x.shape[-1]).sum(0)
            d['sa'] += fl(hz); d['na'] += fl(zero.float()); d['sp'] += fl(hf * pz); d['np_'] += fl(pz.float()); d['sn'] += fl(hf * nz); d['nn_'] += fl(nz.float()); return None
        if kind == 'bias': out = torch.where(zero, ST[i][lv]['all'], out)
        if kind == 'bit': out = torch.where(zero, torch.where(hf >= 0, ST[i][lv]['mp'], ST[i][lv]['mn']), out)
        return (out.to(h.dtype),) + tuple(a[1:])
    return hook
SC = [None] * len(downs); CAP = [[] for _ in downs]
def capk(i):
    def h_(mod, a):
        if MODE['m'] == 'cap': CAP[i].append(a[0][:, 8::2].reshape(-1, a[0].shape[-1]).float().abs().cpu())
    return h_
cap_h = [d.register_forward_pre_hook(capk(i)) for i, d in enumerate(downs)]
MODE['m'] = 'cap'
for b in range(0, 40, 10): m(seqs[b:b + 10].cuda())
for i in range(len(downs)): X_ = torch.cat(CAP[i]).cuda(); SC[i] = X_.sort(0).values[int(.999 * (X_.shape[0] - 1))]; CAP[i] = None; del X_
for h_ in cap_h: h_.remove()
MODE['m'] = None
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
for lv in (7, 3):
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
EV = seqs[40:100]; LP0 = []; res = {}
CONDS = [None] + [(k, lv) for lv in (7, 3) for k in ('rtn', 'bias', 'bit')]
for c in CONDS:
    MODE['m'] = c; nm = 'clean' if c is None else f'{c[0]}_int{4 if c[1] == 7 else 3}'; kl = 0.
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
for q in ('int4', 'int3'):
    for base in ('rtn', 'bias'):
        d = np.array(res[f'bit_{q}']['corr']) - np.array(res[f'{base}_{q}']['corr']); bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)]
        res[f'{q}_bit_minus_{base}'] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; print(q, base, res[f'{q}_bit_minus_{base}'], flush=True)
json.dump(res, open(os.path.join(H, f'qz4_{TAG}.json'), 'w'), indent=1)
