import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; LAB = sys.argv[2] if len(sys.argv) > 2 else 'later'; sys.argv = [sys.argv[0], NAME]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('# calibrate per-neuron')])
torch.set_grad_enabled(False); torch.manual_seed(0); nL = len(blocks); L = nL // 2; NS = 200; EV = seqs[0:NS].cuda()
S = {}; mlp = lambda b: b.mlp
hk = [mlp(blocks[L]).register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0][:, 8:].float().cpu())),
      downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].half().cpu())),
      downs[L + 2].register_forward_pre_hook(lambda mod, a: S.__setitem__('h2', a[0][:, 8:].half().cpu()))]
if LAB == 'sae':
    hk.append(blocks[L].register_forward_pre_hook(lambda mod, a, kw: S.__setitem__('r', (a[0] if a else kw['hidden_states'])[:, 8:].float()), with_kwargs=True))
    from sae_lens import SAE
    sae = SAE.from_pretrained('gemma-scope-2b-pt-res-canonical', f'layer_{L - 1}/width_16k/canonical', device='cuda'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
X, Hh, H2, A = [], [], [], []
for b in range(0, NS, 10):
    m(EV[b:b + 10]); X.append(S['x']); Hh.append(S['h']); H2.append(S['h2'])
    if LAB == 'sae': A.append((sae.encode(S['r'].reshape(-1, S['r'].shape[-1])) > 0).cpu())
[h_.remove() for h_ in hk]
X = torch.cat(X).reshape(-1, X[0].shape[-1]); Hf = torch.cat(Hh).reshape(-1, Hh[0].shape[-1]).float(); H2 = torch.cat(H2).reshape(-1, H2[0].shape[-1]).float(); N = X.shape[0]; T = N // NS
dff = Hf.shape[1]
if LAB == 'sae':
    A = torch.cat(A); Y = A[:, A.float().sum(0).topk(500).indices].float(); del A
else:
    p2 = torch.quantile(H2[torch.randperm(N)[:20000]].abs(), .9, 0); sel = torch.randperm(H2.shape[1])[:500]; Y = (H2[:, sel].abs() >= p2[sel]).float()
del H2
p90 = torch.quantile(Hf[torch.randperm(N)[:20000]].abs(), .9, 0); q = Hf.abs() < p90
perm = torch.randperm(dff)[:3072]
codes = {'quiet_bits': (torch.sign(Hf) * q)[:, perm], 'random_hyperplane_bits': torch.sign((X - X.mean(0)) @ torch.randn(X.shape[1], 3072)), 'loud_values': (Hf * ~q)[:, perm]}
tr = torch.arange(N) < 160 * T; te = ~tr; Ytr, Yte = Y[tr].cuda(), Y[te].cuda()
def auroc(s, y):
    o = s.argsort(0); r = torch.empty_like(s); r.scatter_(0, o, torch.arange(1, s.shape[0] + 1, device=s.device, dtype=s.dtype)[:, None].expand_as(s))
    npos = y.sum(0); nneg = y.shape[0] - npos; return ((r * y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg).clamp(min=1)
def fit(Xc):
    Xtr, Xte = Xc[tr].cuda(), Xc[te].cuda(); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    torch.set_grad_enabled(True); lin = torch.nn.Linear(Xc.shape[1], 500).cuda(); opt = torch.optim.Adam(lin.parameters(), 3e-3, weight_decay=1e-4)
    for it in range(400):
        idx = torch.randint(0, Xtr.shape[0], (4096,), device='cuda'); loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr[idx]), Ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    torch.set_grad_enabled(False); a = auroc(lin(Xte), Yte); ok = (Yte.sum(0) >= 5) & (Yte.sum(0) <= Yte.shape[0] - 5); r = float(a[ok].median()); del Xtr, Xte, lin; return r
res = {name: {k: fit(Xc[:, :k]) for k in (16, 64, 256, 1024, 3072)} for name, Xc in codes.items()}
B = (Hf[:, perm] > 0).float(); p1 = (B.T @ Y) / Y.sum(0).clamp(min=1); p0 = (B.T @ (1 - Y)) / (1 - Y).sum(0).clamp(min=1)
au = .5 * (p1 + 1 - p0); au = torch.maximum(au, 1 - au)
res['single_best_bit_AUROC_median'] = float(au.max(0).values.median()); res['single_median_bit_AUROC'] = float(au.median()); res['layer'] = L; res['labels'] = LAB
print(NAME, json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, f"r1m_{TAG}_{LAB}.json"), 'w'), indent=1)
