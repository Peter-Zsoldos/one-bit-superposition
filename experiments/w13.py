import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:100000] if t.strip())[:4_000_000])['input_ids']; seqs = torch.tensor(ids[:700 * 128]).view(700, 128)
mlp = m.transformer.h[L].mlp; cap = {}
h1 = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach()))
h2 = mlp.register_forward_hook(lambda mod, a, o: cap.__setitem__('o', o.detach()))
h3 = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach()))
A, Z, X = [], [], []
with torch.no_grad():
    for b in range(0, 700, 16):
        m(seqs[b:b + 16].cuda()); a = cap['a'][:, 8:].reshape(-1, 3072); o = cap['o'][:, 8:].reshape(-1, 768); x = cap['x'][:, 8:].reshape(-1, 768)
        A.append(a.half().cpu()); X.append(x.half().cpu()); Z.append(sae.encode(o - o.mean(-1, keepdim=True)).to_sparse().cpu())
for hh in (h1, h2, h3): hh.remove()
A = torch.cat(A).float(); X = torch.cat(X).float(); Zs = torch.cat(Z).coalesce(); N = A.shape[0]; print('tokens', N, flush=True)
rate = torch.bincount(Zs.indices()[1], minlength=Zs.shape[1]).float() / N; lat = torch.argsort(rate, descending=True)[:3000]; lat = lat[rate[lat] >= .002]
Y = (Zs.index_select(1, lat).to_dense() > 0).float(); del Zs, Z
p75 = torch.quantile(A[:20000].abs(), .75, 0); p90 = torch.quantile(A[:20000].abs(), .90, 0)
feats = {'A_weaksign': torch.where(A.abs() < p75, torch.sign(A), torch.zeros_like(A)),
         'B_strong': torch.where(A.abs() >= p90, A, torch.zeros_like(A)),
         'C_all': A,
         'D_randproj': torch.relu(X @ torch.randn(768, 3072) / 768 ** .5) }
Rz = X @ torch.randn(768, 3072, generator=torch.Generator().manual_seed(7)) / 768 ** .5; rq = torch.quantile(Rz[:20000].abs(), .75, 0)
feats['E_randsign'] = torch.where(Rz.abs() < rq, torch.sign(Rz), torch.zeros_like(Rz)); del Rz   # binary control matched to A
Wfc = m.transformer.h[L].mlp.c_fc.weight.detach().cpu(); bfc = m.transformer.h[L].mlp.c_fc.bias.detach().cpu()
Pn = X @ Wfc + bfc; pq = torch.quantile(Pn[:20000].abs(), .75, 0)
feats['F_preact_weaksign'] = torch.where(Pn.abs() < pq, torch.sign(Pn), torch.zeros_like(Pn)); del Pn   # same neurons, pre-activation sign
perm = torch.randperm(N); tr, te = perm[:60000], perm[60000:80000]; res = {}
for nm, F in feats.items():
    Ft = F.cuda(); mu, sd = Ft[tr].mean(0), Ft[tr].std(0) + 1e-6; Ft = (Ft - mu) / sd
    Xtr, Xte = Ft[tr], Ft[te]; Ytr = Y[tr].cuda(); best = None
    for lam in (1e1, 1e2, 1e3, 1e4):
        Wt = torch.linalg.solve(Xtr.T @ Xtr + lam * torch.eye(3072, device='cuda'), Xtr.T @ (Ytr - Ytr.mean(0)))
        P = (Xte @ Wt).cpu().numpy(); yt = Y[te].numpy()
        au = np.array([roc_auc_score(yt[:, j], P[:, j]) if 0 < yt[:, j].sum() < len(yt) else np.nan for j in range(yt.shape[1])])
        if best is None or np.nanmedian(au) > np.nanmedian(best[1]): best = (lam, au)
    res[nm] = best[1]; print(nm, 'lam', best[0], 'median AUROC %.3f' % np.nanmedian(best[1]), 'frac>.9 %.3f' % np.nanmean(best[1] > .9), flush=True)
    del Ft, Xtr, Xte; torch.cuda.empty_cache()
a, b = res['A_weaksign'], res['B_strong']; ok = ~np.isnan(a) & ~np.isnan(b)
summ = {k: dict(median=float(np.nanmedian(v)), frac_gt_90=float(np.nanmean(v > .9))) for k, v in res.items()}
summ['A_beats_B_frac'] = float(np.mean(a[ok] > b[ok])); summ['A_beats_B_by_.05_frac'] = float(np.mean(a[ok] > b[ok] + .05)); summ['n_latents'] = int(ok.sum())
r_rate = np.corrcoef(rate[lat].numpy()[ok], (a - b)[ok])[0, 1]; summ['corr_rate_vs_AminusB'] = float(r_rate)
print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, A=a.tolist(), B=b.tolist(), C=res['C_all'].tolist(), D=res['D_randproj'].tolist(), E=res['E_randsign'].tolist(), rate=rate[lat].tolist()), open(os.path.join(H, f'w13_gpt2_L{L}.json'), 'w'))
