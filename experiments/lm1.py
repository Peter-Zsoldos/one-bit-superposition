import os, sys, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); KIND, SEED = sys.argv[1], int(sys.argv[2]); torch.manual_seed(SEED); np.random.seed(SEED)
V, D, NL, NH, T, BS, STEPS = 50257, 256, 4, 4, 256, 32, 3000
tr = torch.from_numpy(np.load(os.path.join(H, 'lm_train.npy')).astype(np.int64)); va = torch.from_numpy(np.load(os.path.join(H, 'lm_valid.npy')).astype(np.int64))
def act(z):
    g = F.gelu(z)
    if KIND == 'B': return g * (z > 0)
    if KIND == 'C': return torch.where(z < 0, g.detach(), g)
    return g
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D); s.l2 = nn.LayerNorm(D); s.fc = nn.Linear(D, 4 * D); s.pr = nn.Linear(4 * D, D); s.hook = None
    def forward(s, x):
        B_, T_, _ = x.shape; q, k, v = s.qkv(s.l1(x)).view(B_, T_, 3, NH, D // NH).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T_, D))
        h = act(s.fc(s.l2(x)))
        if s.hook is not None: h = s.hook(h)
        return x + s.pr(h)
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.te = nn.Embedding(V, D); s.pe = nn.Embedding(T, D); s.bl = nn.ModuleList([Block() for _ in range(NL)]); s.lf = nn.LayerNorm(D)
        for p in s.modules():
            if isinstance(p, (nn.Linear, nn.Embedding)): nn.init.normal_(p.weight, 0, .02)
            if isinstance(p, nn.Linear): nn.init.zeros_(p.bias)
    def forward(s, x):
        h = s.te(x) + s.pe(torch.arange(x.shape[1], device=x.device))
        for b in s.bl: h = b(h)
        return s.lf(h) @ s.te.weight.T
m = LM().cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3, betas=(.9, .95), weight_decay=.1)
def batch(src, n): i = torch.randint(0, len(src) - T - 1, (n,)); return torch.stack([src[j:j + T + 1] for j in i]).cuda()
def evaluate():
    m.eval(); g = torch.Generator().manual_seed(123); idx = torch.randint(0, len(va) - T - 1, (256,), generator=g); tot = 0.
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for b in range(0, 256, 32):
            x = torch.stack([va[j:j + T + 1] for j in idx[b:b + 32]]).cuda(); tot += float(F.cross_entropy(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1)))
    m.train(); return tot / 8
for step in range(STEPS):
    lr = 1e-3 * min(1, (step + 1) / 200) * .5 * (1 + math.cos(math.pi * step / STEPS)); [g.__setitem__('lr', lr) for g in opt.param_groups]
    x = batch(tr, BS)
    with torch.autocast('cuda', torch.bfloat16): loss = F.cross_entropy(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    if step % 500 == 0: print(KIND, SEED, step, round(float(loss.detach()), 3), flush=True)
res = dict(kind=KIND, seed=SEED, eval_loss=evaluate())
if KIND == 'A':   # dependence in the trained model: fill the quiet band in all layers
    with torch.no_grad():
        ST = []; x = batch(tr, 64)
        for b in m.bl:
            acc = []; b.hook = lambda h, acc=acc: (acc.append(h.detach().float().reshape(-1, h.shape[-1])), h)[1]
            with torch.autocast('cuda', torch.bfloat16): m(x[:, :-1])
            b.hook = None; A_ = torch.cat(acc); p90 = A_.abs().quantile(.9, 0) if A_.shape[0] < 16_000_000 else None
            A_ = A_[::4]; p90 = A_.abs().quantile(.9, 0); q = A_.abs() < p90
            ST.append(dict(p90=p90, mu=(A_ * q).sum(0) / q.sum(0), mp=(A_ * (q & (A_ >= 0))).sum(0) / (q & (A_ >= 0)).sum(0).clamp_min(1), mn=(A_ * (q & (A_ < 0))).sum(0) / (q & (A_ < 0)).sum(0).clamp_min(1)))
        for mode in ('zero', 'mean', 'sign'):
            for b, s in zip(m.bl, ST):
                def hk(h, s=s, mode=mode):
                    q = h.abs() < s['p90']; fill = torch.zeros_like(h) if mode == 'zero' else (s['mu'].expand_as(h) if mode == 'mean' else torch.where(h >= 0, s['mp'], s['mn']))
                    return torch.where(q, fill.to(h.dtype), h)
                b.hook = hk
            res[f'loss_{mode}'] = evaluate()
            for b in m.bl: b.hook = None
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, f'lm1_{KIND}{SEED}.json'), 'w'), indent=1)
