import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('# calibrate per-neuron')])
torch.set_grad_enabled(False); torch.manual_seed(0); L = 6; EV = seqs[0:300].cuda()
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cuda'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
S = {}; hk = [blocks[L].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0][:, 8:].float())), downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].float()))]
R, Hh = [], []
for b in range(0, 300, 20): m(EV[b:b + 20]); R.append(S['r']); Hh.append(S['h'])
[h_.remove() for h_ in hk]; R, Hh = torch.cat(R), torch.cat(Hh); ns, T = R.shape[0], R.shape[1]
Act = torch.cat([sae.encode(R.reshape(-1, 768)[i:i + 4096]) > 0 for i in range(0, ns * T, 4096)])
top = Act.float().sum(0).topk(500).indices; Y = Act[:, top].float(); del Act
Rf = R.reshape(-1, 768); Hf = Hh.reshape(-1, 3072)
p90 = torch.quantile(Hf[torch.randperm(Hf.shape[0])[:20000]].abs(), .9, 0); q = Hf.abs() < p90
codes = {'quiet_bits': torch.sign(Hf) * q, 'random_hyperplane_bits': torch.sign((Rf - Rf.mean(0)) @ torch.randn(768, 3072, device='cuda')), 'loud_values': Hf * ~q}
tr = torch.arange(ns * T) < 240 * T; te = ~tr
def auroc(s, y):
    o = s.argsort(0); r = torch.empty_like(s); r.scatter_(0, o, torch.arange(1, s.shape[0] + 1, device=s.device, dtype=s.dtype)[:, None].expand_as(s))
    npos = y.sum(0); nneg = y.shape[0] - npos; return ((r * y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg).clamp(min=1)
def fit(X, k):
    torch.set_grad_enabled(True); Xtr, Xte = X[tr], X[te]; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lin = torch.nn.Linear(X.shape[1], 500).cuda(); opt = torch.optim.Adam(lin.parameters(), 3e-3, weight_decay=1e-4)
    for it in range(400):
        idx = torch.randint(0, Xtr.shape[0], (4096,), device='cuda'); loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr[idx]), Y[tr][idx]); opt.zero_grad(); loss.backward(); opt.step()
    torch.set_grad_enabled(False); a = auroc(lin(Xte), Y[te]); ok = Y[te].sum(0) >= 5; return float(a[ok].median())
perm = torch.randperm(3072)
res = {name: {k: fit(X[:, perm[:k]], k) for k in (16, 64, 256, 1024, 3072)} for name, X in codes.items()}
B = (Hf > 0).float(); y = Y; p1 = (B.T @ y) / y.sum(0).clamp(min=1); p0 = (B.T @ (1 - y)) / (1 - y).sum(0).clamp(min=1)
au = .5 * (p1 + (1 - p0)); au = torch.maximum(au, 1 - au)
res['single_best_bit_AUROC_median'] = float(au.max(0).values.median()); res['single_median_bit_AUROC'] = float(au.median())
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 'r1_gpt2_L6.json'), 'w'), indent=1)
