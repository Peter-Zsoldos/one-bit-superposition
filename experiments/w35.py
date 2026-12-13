import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; LAYERS = [int(x) for x in sys.argv[2].split(',')]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('st = [dict() for _ in downs]')]
exec(src)
gpt = hasattr(blocks[0], 'ln_2'); ups = [b.mlp.c_fc if gpt else b.mlp.dense_h_to_4h for b in blocks]
E = m.get_input_embeddings().weight.float(); E = E / E.norm(dim=-1, keepdim=True)
EV = seqs[100:300]; Z, R = {}, {}
hz = [ups[L].register_forward_hook(lambda mod, inp, out, L=L: (Z.setdefault(L, []).append(out[:, 8:-1].float().reshape(-1, out.shape[-1]).cpu().half()), None)[-1]) for L in LAYERS]
hr = [blocks[max(L - 2, 0)].register_forward_hook(lambda mod, inp, out, L=L: (R.setdefault(L, []).append((out[0] if isinstance(out, tuple) else out)[:, 8:-1].float().reshape(-1, (out[0] if isinstance(out, tuple) else out).shape[-1]).cpu().half()), None)[-1]) for L in LAYERS]
with torch.no_grad():
    for r in range(0, EV.shape[0], 10): m(EV[r:r + 10].cuda())
for h in hz + hr: h.remove()
cur = EV[:, 8:-1].reshape(-1); nxt = EV[:, 9:].reshape(-1); g = torch.Generator().manual_seed(0); res = dict(model=NAME, layers={})
def rel(idx, ref, F):             # mean cosine of rows F[idx] to unit mean of F[ref]
    c = F[ref].mean(0); c = c / c.norm(); return float((F[idx] @ c).mean())
for L in LAYERS:
    Zl = torch.cat(Z[L]).float(); Rl = torch.cat(R[L]).float(); Rl = Rl - Rl.mean(0); Rl = Rl / Rl.norm(dim=-1, keepdim=True)
    feats = dict(tok=E[cur.cuda()].cpu(), next=E[nxt.cuda()].cpu(), ctx=Rl)
    nn = torch.randperm(Zl.shape[1], generator=g)[:400]; out = {k: [] for k in ('self', 'near', 'mid')}; agg = {}
    for f, F in feats.items():
        S, N, M_ = [], [], []
        for j in nn.tolist():
            z = Zl[:, j]; o = torch.argsort(z, descending=True); n = len(z)
            loud = o[: n // 200]; near = o[n // 100: n // 10]; mid = o[int(n * .4): int(n * .6)]
            rnd = torch.randint(0, n, (len(near),), generator=g)
            base = rel(rnd, loud, F)
            h1, h2 = loud[0::2], loud[1::2]
            S.append(rel(h2, h1, F) - base); N.append(rel(near, loud, F) - base); M_.append(rel(mid, loud, F) - base)
        agg[f] = dict(self=float(np.mean(S)), near=float(np.mean(N)), mid=float(np.mean(M_)))
        agg[f]['near_over_self'] = agg[f]['near'] / max(agg[f]['self'], 1e-9); agg[f]['near_over_mid'] = agg[f]['near'] / max(abs(agg[f]['mid']), 1e-9)
    res['layers'][L] = agg; print(L, json.dumps(agg), flush=True)
json.dump(res, open(os.path.join(H, f'w35_{TAG}.json'), 'w'), indent=1)
