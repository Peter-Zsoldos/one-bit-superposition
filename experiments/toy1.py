import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(8)
n, d, dff, p = 256, 64, 256, float(os.environ.get('P', .05)); STEPS = int(os.environ.get('STEPS', 4000))
def data(B, g): x = (torch.rand(B, n, generator=g) < p).float() * torch.rand(B, n, generator=g); return x
class M(torch.nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind; s.WE = torch.nn.Parameter(torch.randn(n, d) / d ** .5); s.WU = torch.nn.Parameter(torch.randn(d, n) / d ** .5); s.b = torch.nn.Parameter(torch.zeros(n))
        s.up = torch.nn.Linear(d, dff); s.down = torch.nn.Linear(dff, d)
        if kind != 'gelu': s.gate = torch.nn.Linear(d, dff)
        s.hook = None
    def hidden(s, r):
        if s.kind == 'gelu': return torch.nn.functional.gelu(s.up(r)), None, None
        g, u = s.gate(r), s.up(r); a = torch.nn.functional.silu(g) if s.kind == 'silu' else torch.relu(g); return a * u, g, u
    def forward(s, x):
        r = x @ s.WE; h, g, u = s.hidden(r)
        if s.hook is not None: h = s.hook(h, g, u)
        r = r + s.down(h); return torch.relu(r @ s.WU + s.b)
def train(kind, seed):
    torch.manual_seed(seed); m = M(kind); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=0); g = torch.Generator().manual_seed(seed)
    for t in range(STEPS):
        x = data(1024, g); loss = ((m(x) - x) ** 2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m
def evaluate(m):
    g = torch.Generator().manual_seed(99); xc = data(20000, g); xe = data(20000, g)
    with torch.no_grad():
        h, gg, u = m.hidden(xc @ m.WE); p90 = torch.quantile(h.abs()[::4], .9, 0); w = h.abs() < p90
        C = (h * w).sum(0) / w.sum(0).clamp_min(1); pos = w & (h >= 0); neg = w & (h < 0)
        mp = (h * pos).sum(0) / pos.sum(0).clamp_min(1); mn = (h * neg).sum(0) / neg.sum(0).clamp_min(1)
        out = dict(closed_frac=float((w & (gg < 0)).float().sum() / w.float().sum()) if gg is not None else None, exact_zero_frac=float((h == 0).float().mean()))
        base = ((m(xe) - xe) ** 2).sum(-1).mean().item()
        for nm, f in (('zero', lambda h, g, u: torch.where(h.abs() < p90, torch.zeros_like(h), h)), ('const', lambda h, g, u: torch.where(h.abs() < p90, C.expand_as(h), h)),
                      ('sign', lambda h, g, u: torch.where(h.abs() < p90, torch.where(h >= 0, mp, mn), h))):
            m.hook = f; out[nm] = ((m(xe) - xe) ** 2).sum(-1).mean().item() - base; m.hook = None
        out['base'] = base; out['rec_const'] = 1 - out['const'] / out['zero']; out['rec_sign'] = 1 - out['sign'] / out['zero']
    return out
res = {}
for kind in ('silu', 'relu', 'gelu'):
    for seed in (0, 1, 2):
        m = train(kind, seed); r = evaluate(m); res[f'{kind}_{seed}'] = r
        print(kind, seed, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(res, open(os.path.join(H, f'toy1_p{p}.json'), 'w'), indent=1)
