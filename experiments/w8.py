import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; H = os.path.dirname(os.path.abspath(__file__)); R = np.random.default_rng(0)
NN = int(os.environ.get('NN', 120)); NEV = 64; BS = 16
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16 if 'qwen' in NAME.lower() else torch.float32).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
cal, ev = seqs[:200], seqs[200:200 + NEV]
nl = m.config.num_hidden_layers; LAYERS = sorted(set([nl // 6, nl // 2, (5 * nl) // 6]))
def downproj(L):
    for p in ('transformer.h.{L}.mlp.c_proj', 'model.layers.{L}.mlp.down_proj', 'gpt_neox.layers.{L}.mlp.dense_4h_to_h'):
        try: return m.get_submodule(p.format(L=L))
        except AttributeError: pass
with torch.no_grad():
    clean = [torch.log_softmax(m(ev[b:b + BS].cuda()).logits.float()[:, 8:], -1) for b in range(0, NEV, BS)]
out = {}
for L in LAYERS:
    dp = downproj(L); W = dp.in_features if hasattr(dp, 'in_features') else dp.weight.shape[0]; cap = {}
    h = dp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach()))
    S = []
    with torch.no_grad():
        for b in range(0, 200, BS): m(cal[b:b + BS].cuda()); S.append(cap['a'][:, 8:].reshape(-1, W).float().cpu())
    h.remove(); S = torch.cat(S)
    neurons = sorted(int(n) for n in R.choice(W, NN, replace=False)); res = []
    for n in neurons:
        a = S[:, n].cuda(); mx = a.max(); p90 = torch.quantile(a.abs(), .9)
        keepA = a >= .2 * mx; keepD = a.abs() >= p90
        mu = a.mean(); muA = a[~keepA].mean() if (~keepA).any() else mu
        muAp = a[(~keepA) & (a >= 0)].mean() if ((~keepA) & (a >= 0)).any() else muA; muAn = a[(~keepA) & (a < 0)].mean() if ((~keepA) & (a < 0)).any() else muA
        muDp = a[(~keepD) & (a >= 0)].mean() if ((~keepD) & (a >= 0)).any() else mu; muDn = a[(~keepD) & (a < 0)].mean() if ((~keepD) & (a < 0)).any() else mu
        conds = {
          'MEANABL': lambda v: torch.full_like(v, float(mu)),
          'ZEROABL': lambda v: torch.zeros_like(v),
          'A_zero': lambda v: torch.where(v >= .2 * mx, v, torch.zeros_like(v)),
          'B_const': lambda v: torch.where(v >= .2 * mx, v, torch.full_like(v, float(muA))),
          'C_signmean': lambda v: torch.where(v >= .2 * mx, v, torch.where(v >= 0, torch.full_like(v, float(muAp)), torch.full_like(v, float(muAn)))),
          'D_p90_signmean': lambda v: torch.where(v.abs() >= p90, v, torch.where(v >= 0, torch.full_like(v, float(muDp)), torch.full_like(v, float(muDn)))),
        }
        r = {'n': n, 'frac_keptA': float(keepA.float().mean())}
        for cn, fn in conds.items():
            def hk(mod, aa, fn=fn):
                x = aa[0].clone(); v = x[:, 8:, n].float(); x[:, 8:, n] = fn(v).to(x.dtype); return (x,) + tuple(aa[1:])
            hh = dp.register_forward_pre_hook(hk); kl = []
            with torch.no_grad():
                for i, b in enumerate(range(0, NEV, BS)):
                    lp = torch.log_softmax(m(ev[b:b + BS].cuda()).logits.float()[:, 8:], -1)
                    kl.append((clean[i].exp() * (clean[i] - lp)).sum(-1).mean().item())
            hh.remove(); r[cn] = float(np.mean(kl))
        for cn in ('A_zero', 'B_const', 'C_signmean', 'D_p90_signmean', 'ZEROABL'): r['avoid_' + cn] = 1 - r[cn] / max(r['MEANABL'], 1e-12)
        res.append(r)
    summ = {k: [float(np.median([r[k] for r in res])), float(np.quantile([r[k] for r in res], .25)), float(np.quantile([r[k] for r in res], .75))] for k in res[0] if k.startswith('avoid_') or k == 'frac_keptA'}
    out[f'L{L}'] = dict(summary=summ, per=res); print(TAG, 'L', L, json.dumps({k: [round(x, 3) for x in v] for k, v in summ.items()}), flush=True)
    json.dump(out, open(os.path.join(H, f'w8_{TAG}.json'), 'w'))
