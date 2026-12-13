import os, json, torch, torch.nn as nn, torch.nn.functional as F
os.environ['CUDA_VISIBLE_DEVICES'] = ''; torch.set_num_threads(4); H = os.path.dirname(os.path.abspath(__file__))
d, m, STEPS, B = 32, 128, 6000, 1024
def act(z, kind):
    if kind == 'A': return F.gelu(z)
    if kind == 'B': return F.gelu(z) * (z > 0)
    g = F.gelu(z); return torch.where(z < 0, g.detach(), g)
class Toy(nn.Module):
    def __init__(s, n, kind):
        super().__init__(); s.k = kind; s.W = nn.Parameter(torch.randn(d, n) / d ** .5); s.Win = nn.Linear(d, m); s.Wout = nn.Linear(m, d); s.b = nn.Parameter(torch.zeros(n))
    def forward(s, x):
        r = x @ s.W.T; r = r + s.Wout(act(s.Win(r), s.k)); return F.relu(r @ s.W + s.b)
def batch(n, p): return (torch.rand(B, n) < p).float() * torch.rand(B, n)
res = {}
for ratio in (1, 4, 16):
    n = d * ratio
    for p in (.03, .1):
        for seed in (0, 1):
            for kind in 'ABC':
                torch.manual_seed(seed); M = Toy(n, kind); opt = torch.optim.AdamW(M.parameters(), 3e-3, weight_decay=0)
                for t in range(STEPS):
                    x = batch(n, p); loss = ((M(x) - x) ** 2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
                torch.manual_seed(99)
                with torch.no_grad(): X = torch.cat([batch(n, p) for _ in range(8)]); L = float(((M(X) - X) ** 2).sum(-1).mean())
                res[f'{ratio}_{p}_{seed}_{kind}'] = L; print(ratio, p, seed, kind, round(L, 5), flush=True)
json.dump(res, open(os.path.join(H, 'y4_toy.json'), 'w'), indent=1)
