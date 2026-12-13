import os, sys, json, re, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3-1.7B'; TAG = NAME.split('/')[-1]; torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
if '7B' in NAME:
    from transformers import BitsAndBytesConfig
    m = AutoModelForCausalLM.from_pretrained(NAME, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0}).eval(); TAG += '_q4'
else: m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval()
torch.set_grad_enabled(False)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = tok(RAW)['input_ids']; seqs = torch.tensor(ids[:160 * 128]).view(160, 128)
downs = [l.mlp.down_proj for l in m.model.layers]; ST = []
for i, d in enumerate(downs):          # calibrate per-neuron signed p10/p90 and band means
    acc = []; hk = d.register_forward_pre_hook(lambda mod, a: acc.append(a[0][:, 8:].reshape(-1, a[0].shape[-1]).float()))
    for b in range(0, 60, 10): m.model(seqs[b:b + 10].cuda())       # (full model run per layer is slow but simple)
    hk.remove(); A = torch.cat(acc); dd = {}
    for bq in [float(x) for x in os.environ.get('BANDS', '.1').split(',')]:
        As = A[::2].sort(0).values; n_ = As.shape[0] - 1; lo, hi = As[int(round(bq * n_))], As[int(round((1 - bq) * n_))]; del As; band = (A >= lo) & (A <= hi); pos, neg = band & (A >= 0), band & (A < 0)
        dd[bq] = dict(lo=lo, hi=hi, mean=(A * band).sum(0) / band.sum(0).clamp_min(1), mp=(A * pos).sum(0) / pos.sum(0).clamp_min(1), mn=(A * neg).sum(0) / neg.sum(0).clamp_min(1))
    ST.append(dd); del A, acc
MODE = {'c': 'clean'}
def mk(i):
    def hook(mod, a):
        if MODE['c'] == 'clean': return None
        h = a[0]; kind, bq = MODE['c'][:4], float(MODE['c'][4:]); s = ST[i][bq]; hf = h.float(); band = (hf >= s['lo']) & (hf <= s['hi'])
        fill = s['mean'].expand_as(hf) if kind == 'mean' else torch.where(hf >= 0, s['mp'], s['mn'])
        return (torch.where(band, fill, hf).to(h.dtype),) + tuple(a[1:])
    return hook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
BANDS = [float(x) for x in os.environ.get('BANDS', '.1').split(',')]; CONDS = ['clean'] + [f'{k}{b}' for b in BANDS for k in ('mean', 'sign')]
res = {c: {} for c in CONDS}; OUT = os.path.join(H, f'arc1_{TAG}.json')
if os.path.exists(OUT): res.update(json.load(open(OUT)))
# 1) WikiText KL / loss
EV = seqs[100:160]; LP0 = []
for c in CONDS:
    MODE['c'] = c; kl = 0.; ce = 0.
    if c != 'clean' and 'wiki_KL' in res[c]: continue
    for k, b in enumerate(range(0, EV.shape[0], 10)):
        x = EV[b:b + 10].cuda(); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
        if c == 'clean': LP0.append(lp)
        kl += float((LP0[k].exp() * (LP0[k] - lp)).sum(-1).mean()); ce += float(-lp.gather(-1, x[:, 9:, None]).mean())
    res[c]['wiki_KL'] = kl / 6; res[c]['wiki_loss'] = ce / 6; print(c, res[c], flush=True); json.dump(res, open(OUT, 'w'), indent=1)

ARC = pd.read_parquet(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test-*.parquet'))[0])
def P(r):
    ch = r['choices']; opts = '\n'.join(f'{l}. {t}' for l, t in zip(ch['label'], ch['text']))
    msg = f"{r['question']}\n{opts}\nAnswer with the letter of the correct option only."
    try: s_ = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    except Exception: s_ = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, tokenize=False)
    return s_ + 'The answer is '
rows = [r for _, r in ARC.iterrows()]
LT = [[tok.encode(l, add_special_tokens=False)[0] for l in r['choices']['label']] for r in rows]
for c in CONDS:
    if 'arc_correct' in res[c]: continue
    MODE['c'] = c; corr = []
    for b in range(0, len(rows), 16):
        B = rows[b:b + 16]; enc = tok([P(r) for r in B], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda'); lg = m(**enc).logits[:, -1].float()
        for j, r in enumerate(B):
            sc = lg[j, LT[b + j]]; corr.append(int(r['choices']['label'][int(sc.argmax())] == r['answerKey']))
    res[c]['arc_correct'] = corr; res[c]['arc_acc'] = float(np.mean(corr)); print(c, 'arc', res[c]['arc_acc'], flush=True); json.dump(res, open(OUT, 'w'), indent=1)
MODE['c'] = 'clean'
a = np.array(res['mean0.1']['arc_correct']); b_ = np.array(res['sign0.1']['arc_correct']); d = b_ - a; rng = np.random.RandomState(0)
bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)]; res['diff_sign_minus_mean'] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print('diff', res['diff_sign_minus_mean'], flush=True); json.dump(res, open(OUT, 'w'), indent=1)
