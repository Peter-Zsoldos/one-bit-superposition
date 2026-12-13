import os, sys, json, re, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3-1.7B'; TAG = NAME.split('/')[-1]; torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval(); torch.set_grad_enabled(False)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = tok(RAW)['input_ids']; seqs = torch.tensor(ids[:160 * 128]).view(160, 128)
downs = [l.mlp.down_proj for l in m.model.layers]; ST = []
for i, d in enumerate(downs):          # calibrate per-neuron signed p10/p90 and band means
    acc = []; hk = d.register_forward_pre_hook(lambda mod, a: acc.append(a[0][:, 8:].reshape(-1, a[0].shape[-1]).float()))
    for b in range(0, 60, 10): m.model(seqs[b:b + 10].cuda())       # (full model run per layer is slow but simple)
    hk.remove(); A = torch.cat(acc); dd = {}
    for bq in [float(x) for x in os.environ.get('BANDS', '.1').split(',')]:
        lo, hi = torch.quantile(A[::2], bq, 0), torch.quantile(A[::2], 1 - bq, 0); band = (A >= lo) & (A <= hi); pos, neg = band & (A >= 0), band & (A < 0)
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
res = {c: {} for c in CONDS}; OUT = os.path.join(H, f'c1b_{TAG}.json')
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
# 2) MATH teacher-forced solution loss, 3) MATH accuracy
P = [json.loads(l) for l in open(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl'))[0], encoding='utf-8')]
def prompt(p): return tok.apply_chat_template([{'role': 'user', 'content': p['problem'] + '\nPut the final answer in \\boxed{}.'}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
def boxed(s):
    i = s.rfind('\\boxed{');
    if i < 0: return None
    j = i + 7; d = 1; out = ''
    while j < len(s) and d:
        ch = s[j]; d += (ch == '{') - (ch == '}')
        if d: out += ch
        j += 1
    return out
def norm(a): return re.sub(r'\\left|\\right|\\!|\s|\$|\\,|\^\\circ|\\text\{[^}]*\}|dfrac', lambda mm: 'frac' if mm.group(0) == 'dfrac' else '', a or '').rstrip('.')
GS = pd.read_parquet(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet'))[0])
GSM = [dict(problem=q, answer=a.split('####')[-1].strip().replace(',', '')) for q, a in zip(GS['question'], GS['answer'])]
NPROB = int(os.environ.get('NPROB', 300))
def num(t):
    b = boxed(t)
    if b is None:
        if not os.environ.get('LASTNUM'): return None
        mm = re.findall(r'-?\d[\d,]*\.?\d*', t); return mm[-1].replace(',', '').rstrip('.') if mm else None
    b = b.replace(',', '').replace('$', '').replace('\\%', '').strip(); mm = re.findall(r'-?\d+\.?\d*', b)
    return mm[-1].rstrip('.') if mm else b
for c in CONDS:
    MODE['c'] = c
    for dname, PP, judge in (('math', P[:NPROB], lambda t, p: norm(boxed(t)) == norm(p['answer'])), ('gsm8k', GSM[:NPROB], lambda t, p: (num(t) or '').lstrip('0') == p['answer'].lstrip('0') or (num(t) is not None and num(t).replace('.0', '') == p['answer']))):
        if f'{dname}_correct' in res[c] or dname not in os.environ.get('DSETS', 'math,gsm8k').split(','): continue
        ok = []; outs = []
        BS = int(os.environ.get('BS', 10)); OF = os.path.join(H, f'c1b_{TAG}_{c}_{dname}_outputs.json')
        if os.path.exists(OF) and os.environ.get('LASTNUM'):
            outs = json.load(open(OF)); ok = [bool(judge(t, p)) for t, p in zip(outs, PP)]
        for b in (range(0, len(PP), BS) if not outs else []):
            batch = [prompt(p) for p in PP[b:b + BS]]; enc = tok(batch, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            g = m.generate(**enc, max_new_tokens=int(os.environ.get('MAXNEW', 1536)), do_sample=False, pad_token_id=tok.pad_token_id)
            for k, p in enumerate(PP[b:b + BS]):
                t = tok.decode(g[k, enc['input_ids'].shape[1]:], skip_special_tokens=True); outs.append(t); ok.append(bool(judge(t, p)))
        res[c][f'{dname}_correct'] = ok; res[c][f'{dname}_acc'] = float(np.mean(ok)); res[c][f'{dname}_no_box'] = float(np.mean([boxed(o) is None for o in outs]))
        json.dump(outs, open(os.path.join(H, f'c1b_{TAG}_{c}_{dname}_outputs.json'), 'w')); json.dump(res, open(OUT, 'w'), indent=1)
        print(c, dname, res[c][f'{dname}_acc'], 'no_box', res[c][f'{dname}_no_box'], flush=True)
# paired statistics: mean vs sign per band (McNemar exact) and bootstrap CIs
from scipy.stats import binomtest
stats = {}
for b in BANDS:
    for d in os.environ.get('DSETS', 'math,gsm8k').split(','):
        a, s_ = np.array(res[f'mean{b}'][f'{d}_correct']), np.array(res[f'sign{b}'][f'{d}_correct']); cl = np.array(res['clean'][f'{d}_correct'])
        n01, n10 = int((~a & s_).sum()), int((a & ~s_).sum())
        bs = np.random.default_rng(0).integers(0, len(a), (5000, len(a)))
        stats[f'{d}_band{b}'] = dict(clean=float(cl.mean()), mean=float(a.mean()), sign=float(s_.mean()), sign_minus_mean=float(s_.mean() - a.mean()),
            ci95_sign_minus_mean=[float(np.percentile(s_[bs].mean(1) - a[bs].mean(1), 2.5)), float(np.percentile(s_[bs].mean(1) - a[bs].mean(1), 97.5))],
            mcnemar_p=float(binomtest(n01, n01 + n10, .5).pvalue) if n01 + n10 else 1.0, recovered_frac=float((s_.mean() - a.mean()) / max(cl.mean() - a.mean(), 1e-9)))
res['stats'] = stats; print(json.dumps(stats, indent=1)); json.dump(res, open(OUT, 'w'), indent=1)
