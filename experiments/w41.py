import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w38.py'), encoding='utf-8').read(); src = src[:src.index("res = dict(model=NAME")]
exec(src)
XS = [[] for _ in range(nL)]; YS = [[] for _ in range(nL)]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (XS[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::4].half().cpu()), None)[-1]) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].cuda())
for h_ in hk: h_.remove()
P = [None] * nL; ACC = []; BASE = []
for i in range(nL):
    A = torch.cat(XS[i]).float().cuda(); XS[i] = None; loud = A.abs() >= st[i]['p90']
    R = (A * loud) @ Wd[i].T.detach().float(); R = torch.cat([R, torch.ones(R.shape[0], 1, device=R.device)], 1)
    Y = torch.sign(A); Y[Y == 0] = 1
    n = R.shape[0]; tr, te = slice(0, int(.8 * n)), slice(int(.8 * n), n)
    G_ = R[tr].T @ R[tr]; lam = 1e-2 * G_.diagonal().mean()
    W = torch.linalg.solve(G_ + lam * torch.eye(G_.shape[0], device=R.device), R[tr].T @ Y[tr])
    pr = torch.sign(R[te] @ W); wk = ~loud[te]
    ACC.append(float(((pr == Y[te]) & wk).sum() / wk.sum()))
    maj = torch.sign(Y[tr].mean(0)); maj[maj == 0] = 1; BASE.append(float(((maj.expand_as(Y[te]) == Y[te]) & wk).sum() / wk.sum()))
    P[i] = W.half(); del A, R, Y, G_
res = dict(model=NAME, acc_weak=float(np.mean(ACC)), majority=float(np.mean(BASE)), acc_layers=ACC)
print('bit accuracy from loud output', res['acc_weak'], 'majority', res['majority'], flush=True)
def mkp(i):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']
        R = (v * ~weak) @ Wd[i].T.detach().float(); R = torch.cat([R, torch.ones(*R.shape[:-1], 1, device=R.device)], -1)
        ps = (R @ P[i].float()) >= 0
        nv = torch.where(weak, torch.where(ps, s['mp'], s['mn']), v); y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def klp():
    out = []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            hs = [d.register_forward_pre_hook(mkp(i)) for i, d in enumerate(downs)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            for h_ in hs: h_.remove()
            out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
    return float(np.mean(out))
res['S'] = kl('BASE'); res['CONST'] = kl('CONST'); res['PRED'] = klp(); res['share'] = (res['CONST'] - res['PRED']) / (res['CONST'] - res['S'])
print(json.dumps({k: res[k] for k in ('S', 'CONST', 'PRED', 'share')}, indent=1)); json.dump(res, open(os.path.join(H, f'w41_{TAG}.json'), 'w'), indent=1)
