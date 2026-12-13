import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:100000] if t.strip())[:4_000_000])['input_ids']; seqs = torch.tensor(ids[:500 * 128]).view(500, 128)
mlp = m.transformer.h[L].mlp; cap = {}
h1 = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach()))
h2 = mlp.register_forward_hook(lambda mod, a, o: cap.__setitem__('o', o.detach()))
A, E, X = [], [], []
h3 = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach()))
with torch.no_grad():
    for b in range(0, 500, 16):
        m(seqs[b:b + 16].cuda()); a = cap['a'][:, 8:].reshape(-1, 3072); o = cap['o'][:, 8:].reshape(-1, 768); oc = o - o.mean(-1, keepdim=True)
        A.append(a.half().cpu()); E.append((oc - sae.decode(sae.encode(oc))).cpu()); X.append(cap['x'][:, 8:].reshape(-1, 768).half().cpu())
for hh in (h1, h2, h3): hh.remove()
A = torch.cat(A).float(); E = torch.cat(E); X = torch.cat(X).float(); N = A.shape[0]; print('tokens', N, 'err var share', flush=True)
p75 = torch.quantile(A[:20000].abs(), .75, 0); p90 = torch.quantile(A[:20000].abs(), .90, 0)
RP = torch.randn(768, 3072, generator=torch.Generator().manual_seed(7)) / 768 ** .5; Rz = X @ RP; rq = torch.quantile(Rz[:20000].abs(), .75, 0)
feats = {'A_weaksign': torch.where(A.abs() < p75, torch.sign(A), torch.zeros_like(A)), 'B_strong': torch.where(A.abs() >= p90, A, torch.zeros_like(A)),
         'C_all': A, 'E_randsign': torch.where(Rz.abs() < rq, torch.sign(Rz), torch.zeros_like(Rz))}; del Rz, X
perm = torch.randperm(450 * 120); tr, te = perm[:40000], perm[40000:54000]; res = {}; W = {}   # rows 450-499 held out for the splice
for nm, F in feats.items():
    Ft = F.cuda(); mu, sd = Ft[tr].mean(0), Ft[tr].std(0) + 1e-6; Ft = (Ft - mu) / sd; Et = E.cuda(); em = Et[tr].mean(0); best = None
    for lam in (1e1, 1e2, 1e3, 1e4):
        Wt = torch.linalg.solve(Ft[tr].T @ Ft[tr] + lam * torch.eye(3072, device='cuda'), Ft[tr].T @ (Et[tr] - em))
        P = Ft[te] @ Wt + em; r2 = float(1 - ((Et[te] - P) ** 2).sum() / ((Et[te] - Et[te].mean(0)) ** 2).sum())
        if best is None or r2 > best[1]: best = (lam, r2, Wt, mu, sd, em)
    res[nm] = best[1]; W[nm] = best; print(nm, 'lam', best[0], 'R2(SAE error) %.3f' % best[1], flush=True); del Ft, Et; torch.cuda.empty_cache()
# causal splice on held-out text
ev = seqs[450:500]  # eval text (also not in ridge test split? rows 450-499 overlap training tokens; see note)
def run(mode):
    def post(mod, a, o):
        y = o.clone(); v = y[:, 8:]; mu_ = v.mean(-1, keepdim=True); oc = v - mu_; rec = sae.decode(sae.encode(oc))
        if mode in W:
            lam, r2, Wt, mu, sd, em = W[mode]; a = cap['a'][:, 8:].reshape(-1, 3072).float()
            if mode == 'E_randsign':
                rz = cap['xx'][:, 8:].reshape(-1, 768).float() @ RP.cuda(); f = torch.where(rz.abs() < rq.cuda(), torch.sign(rz), torch.zeros_like(rz))
            else:
                f = {'A_weaksign': torch.where(a.abs() < p75.cuda(), torch.sign(a), torch.zeros_like(a)), 'B_strong': torch.where(a.abs() >= p90.cuda(), a, torch.zeros_like(a))}[mode]
            rec = rec + (((f - mu) / sd) @ Wt + em).view(rec.shape)
        elif mode == 'MEANERR':
            rec = rec + W['A_weaksign'][5].view(1, 1, -1)
        y[:, 8:] = rec + mu_ if mode != 'clean' else v; return y
    hh = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); hx = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('xx', o.detach())); hp = mlp.register_forward_hook(post); Ls = []
    with torch.no_grad():
        for b in range(0, 50, 10):
            x = ev[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    hh.remove(); hx.remove(); hp.remove(); return float(np.mean(Ls))
ce = {k: run(k) for k in ('clean', 'sae', 'MEANERR', 'A_weaksign', 'B_strong', 'E_randsign')}
rec = {k: (ce['sae'] - ce[k]) / max(ce['sae'] - ce['clean'], 1e-9) for k in ('MEANERR', 'A_weaksign', 'B_strong', 'E_randsign')}
out = dict(R2=res, ce=ce, splice_recovery=rec, T1=bool(res['A_weaksign'] >= res['B_strong'] and res['A_weaksign'] >= 2 * res['E_randsign'] and rec['A_weaksign'] >= .3))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(H, f'w14_gpt2_L{L}.json'), 'w'), indent=1)
