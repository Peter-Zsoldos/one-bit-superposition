import os, sys, json, re, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3-1.7B'; TAG = NAME.split('/')[-1]; torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = 'left'
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval(); torch.set_grad_enabled(False)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = tok(RAW)['input_ids']; seqs = torch.tensor(ids[:160 * 128]).view(160, 128)
downs = [l.mlp.down_proj for l in m.model.layers]; ST = []
for i, d in enumerate(downs):          # calibrate per-neuron signed p10/p90 and band means
    acc = []; hk = d.register_forward_pre_hook(lambda mod, a: acc.append(a[0][:, 8:].reshape(-1, a[0].shape[-1]).float()))
    for b in range(0, 60, 10): m.model(seqs[b:b + 10].cuda())       # (full model run per layer is slow but simple)
    hk.remove(); A = torch.cat(acc); lo, hi = torch.quantile(A[::2], .1, 0), torch.quantile(A[::2], .9, 0); band = (A >= lo) & (A <= hi)
    pos, neg = band & (A >= 0), band & (A < 0)
    ST.append(dict(lo=lo, hi=hi, mean=(A * band).sum(0) / band.sum(0).clamp_min(1), mp=(A * pos).sum(0) / pos.sum(0).clamp_min(1), mn=(A * neg).sum(0) / neg.sum(0).clamp_min(1))); del A, acc
MODE = {'c': 'clean'}
def mk(i):
    def hook(mod, a):
        if MODE['c'] == 'clean': return None
        h = a[0]; s = ST[i]; hf = h.float(); band = (hf >= s['lo']) & (hf <= s['hi'])
        fill = dict(mean=s['mean'].expand_as(hf), zero=torch.zeros_like(hf), sign=torch.where(hf >= 0, s['mp'], s['mn']))[MODE['c']]
        return (torch.where(band, fill, hf).to(h.dtype),) + tuple(a[1:])
    return hook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
CONDS = ['clean', 'mean', 'sign', 'zero']; res = {c: {} for c in CONDS}
# 1) WikiText KL / loss
EV = seqs[100:160]; LP0 = []
for c in CONDS:
    MODE['c'] = c; kl = 0.; ce = 0.
    for k, b in enumerate(range(0, EV.shape[0], 10)):
        x = EV[b:b + 10].cuda(); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
        if c == 'clean': LP0.append(lp)
        kl += float((LP0[k].exp() * (LP0[k] - lp)).sum(-1).mean()); ce += float(-lp.gather(-1, x[:, 9:, None]).mean())
    res[c]['wiki_KL'] = kl / 6; res[c]['wiki_loss'] = ce / 6; print(c, res[c], flush=True)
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
for c in CONDS:
    MODE['c'] = c; tl = []
    for p in P[:200]:
        pr = tok(prompt(p), add_special_tokens=False)['input_ids']; so = tok(p['solution'], add_special_tokens=False)['input_ids'][:384]
        x = torch.tensor([pr + so]).cuda(); lp = torch.log_softmax(m(x).logits.float()[0, len(pr) - 1:-1], -1)
        tl.append(float(-lp.gather(-1, x[0, len(pr):, None]).mean()))
    res[c]['math_solution_loss'] = float(np.mean(tl))
    ok = []; outs = []
    for b in range(0, 100, 10):
        batch = [prompt(p) for p in P[b:b + 10]]; enc = tok(batch, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        g = m.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
        for k, p in enumerate(P[b:b + 10]):
            t = tok.decode(g[k, enc['input_ids'].shape[1]:], skip_special_tokens=True); outs.append(t); ok.append(norm(boxed(t)) == norm(p['answer']))
    res[c]['math_acc'] = float(np.mean(ok)); res[c]['math_mean_len'] = float(np.mean([len(o) for o in outs]))
    json.dump(outs, open(os.path.join(H, f'c1_{TAG}_{c}_outputs.json'), 'w'))
    print(c, res[c], flush=True)
json.dump(res, open(os.path.join(H, f'c1_{TAG}.json'), 'w'), indent=1)
