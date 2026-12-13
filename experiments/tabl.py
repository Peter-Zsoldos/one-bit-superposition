import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')])
torch.set_grad_enabled(False); torch.manual_seed(0); L = len(blocks) // 2; s = st[L]; dff = s['p90'].shape[0]
EV = seqs[100:140].cuda(); NEU = torch.randperm(dff)[:384].tolist()
# per-neuron mean of ALL values (Goodfire mean) and weak-value pool for resampling
S = {}; hk = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].float()))
pool = []
for b in range(0, 100, 10): m(seqs[b:b + 10].cuda()); pool.append(S['h'].reshape(-1, dff)[:, NEU].cpu())
hk.remove(); pool = torch.cat(pool); allmean = pool.mean(0).cuda()
LP0 = []
for b in range(0, 40, 10): LP0.append(torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1))
def run(j, mode):
    n = NEU[j]; tot = 0.
    for k, b in enumerate(range(0, 40, 10)):
        def hook(mod, a):
            x = a[0].clone(); v = x[:, 8:, n].float(); w = v.abs() < s['p90'][n]
            if mode == 'zero': f = torch.zeros_like(v)
            elif mode == 'mean': f = torch.full_like(v, float(allmean[j]))
            elif mode == 'sign': f = torch.where(v >= 0, s['mp'][n], s['mn'][n]).expand_as(v)
            else:
                pw = pool[:, j]; pw = pw[pw.abs() < float(s['p90'][n])].cuda(); f = pw[torch.randint(0, len(pw), v.shape, device='cuda')]
            x[:, 8:, n] = torch.where(w, f, v).to(x.dtype); return (x,)
        h_ = downs[L].register_forward_pre_hook(hook); lp = torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1); h_.remove()
        tot += float((LP0[k].exp() * (LP0[k] - lp)).sum(-1).mean())
    return tot / 4
R = {md: np.array([run(j, md) for j in range(len(NEU))]) for md in ('resample', 'mean', 'sign', 'zero')}
res = {f'spearman_{md}_vs_resample': float(spearmanr(R[md], R['resample']).correlation) for md in ('mean', 'sign', 'zero')}
k = len(NEU) // 10; top = {md: set(np.argsort(-R[md])[:k]) for md in R}
res.update({f'top10_overlap_{a}_{b}': len(top[a] & top[b]) / k for a, b in (('mean', 'sign'), ('mean', 'resample'), ('sign', 'resample'), ('zero', 'resample'))})
res.update({f'median_KL_{md}': float(np.median(R[md])) for md in R}); res['layer'] = L
print(NAME, json.dumps(res), flush=True); json.dump(dict(res=res, raw={k_: v.tolist() for k_, v in R.items()}, neurons=NEU), open(os.path.join(H, f"tabl_{NAME.split('/')[-1]}.json"), 'w'))
