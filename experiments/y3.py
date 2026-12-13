import os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
os.environ['CUDA_VISIBLE_DEVICES'] = ''; torch.set_num_threads(8); H = os.path.dirname(os.path.abspath(__file__))
d, m, STEPS, B = 32, 128, 6000, 1024
class Toy(nn.Module):
    def __init__(s, n):
        super().__init__(); s.W = nn.Parameter(torch.randn(d, n) / d ** .5); s.Win = nn.Linear(d, m); s.Wout = nn.Linear(m, d); s.b = nn.Parameter(torch.zeros(n))
    def forward(s, x, hk=None):
        r = x @ s.W.T; h = F.gelu(s.Win(r))
        if hk is not None: h = hk(h)
        r = r + s.Wout(h); return F.relu(r @ s.W + s.b)
def batch(n, p): return (torch.rand(B, n) < p).float() * torch.rand(B, n)
res = {}
for ratio in (1, 2, 4, 8, 16):
    n = d * ratio; imp = .9 ** torch.arange(n).float() * 0 + 1   # equal importance
    for p in (.01, .03, .1):
        for seed in (0, 1):
            torch.manual_seed(seed); M = Toy(n); opt = torch.optim.AdamW(M.parameters(), 3e-3, weight_decay=0)
            for t in range(STEPS):
                x = batch(n, p); loss = ((M(x) - x) ** 2 * imp).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                X = batch(n, p); X = torch.cat([batch(n, p) for _ in range(8)]); Hs = F.gelu(M.Win(X @ M.W.T)); thr = Hs.abs().quantile(.9, 0)
                q = Hs.abs() < thr; mp = (Hs * (q & (Hs >= 0))).sum(0) / (q & (Hs >= 0)).sum(0).clamp_min(1); mn = (Hs * (q & (Hs < 0))).sum(0) / (q & (Hs < 0)).sum(0).clamp_min(1); mu = (Hs * q).sum(0) / q.sum(0).clamp_min(1)
                L = lambda hk: float(((M(X, hk) - X) ** 2).sum(-1).mean())
                base = L(None); z = L(lambda h: torch.where(h.abs() < thr, torch.zeros_like(h), h))
                sg = L(lambda h: torch.where(h.abs() < thr, torch.where(h >= 0, mp, mn), h)); mean = L(lambda h: torch.where(h.abs() < thr, mu.expand_as(h), h))
                noMLP = L(lambda h: torch.zeros_like(h))
            r = dict(loss=base, dmg_zero=z - base, rep_sign=(z - sg) / max(z - base, 1e-9), rep_mean=(z - mean) / max(z - base, 1e-9), dmg_share=(z - base) / max(noMLP - base, 1e-9))
            res[f'{ratio}_{p}_{seed}'] = r; print(ratio, p, seed, {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(res, open(os.path.join(H, 'y3_toy.json'), 'w'), indent=1)
