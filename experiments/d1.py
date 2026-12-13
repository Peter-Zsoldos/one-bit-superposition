import os, sys, json, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'gpt2'; sys.argv = [sys.argv[0], NAME]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')].replace('.cuda()', '')
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); CAL = seqs[0:150]; EV = seqs[160:220]; res = {}
nL = len(downs); GPT = NAME == 'gpt2'
for L in [nL // 6, nL // 2, (5 * nL) // 6]:
    s = st[L]; Wd = (downs[L].weight.float() if GPT else downs[L].weight.float().T)        # dff x d
    mlp = blocks[L].mlp; S = {}
    def weakv(h):
        wk = h.abs() < s['p90']; return (h * wk) @ Wd, (torch.where(h >= 0, s['mp'], s['mn']) * wk) @ Wd, wk
    h1 = mlp.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0].float())); h2 = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].float()))
    X, V = [], []
    for b in range(0, CAL.shape[0], 10):
        m(CAL[b:b + 10]); d = S['x'].shape[-1]
        X.append(S['x'][:, 8:].reshape(-1, d)); V.append(weakv(S['h'][:, 8:].reshape(-1, Wd.shape[0]))[0])
    h1.remove(); h2.remove(); X = torch.cat(X); V = torch.cat(V)
    mx, mv = X.mean(0), V.mean(0); Xc, Vc = X - mx, V - mv
    lam = 1e-3 * Xc.pow(2).sum(0).mean() * X.shape[0] / X.shape[1]
    A = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(X.shape[1]), Xc.T @ Vc)
    del X, V, Xc, Vc
    MODE = {}
    def pre(mod, a): S['x'] = a[0].float()
    def fwd(mod, a, o):
        if not MODE: return None
        h = a[0].float(); sh = h.shape; h2_ = h.reshape(-1, sh[-1]); real, sgn, wk = weakv(h2_); loud = (h2_ * ~wk) @ Wd
        k = MODE['k']; x = S['x'].reshape(-1, S['x'].shape[-1])
        w = {'zero': 0 * real, 'const': mv.expand_as(real), 'linear': (x - mx) @ A + mv, 'sign': sgn, 'real': real}[k]
        out = loud + w + (downs[L].bias.float() if downs[L].bias is not None else 0)
        return out.reshape(*sh[:-1], -1).to(o.dtype)
    h1 = mlp.register_forward_pre_hook(pre); h2 = downs[L].register_forward_hook(fwd)
    LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1) for b in range(0, EV.shape[0], 10)]
    # held-out variance explained
    MODE.clear(); Xh, Vh = [], []
    h3 = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].float()))
    for b in range(0, EV.shape[0], 10):
        m(EV[b:b + 10]); Xh.append(S['x'][:, 8:].reshape(-1, S['x'].shape[-1])); Vh.append(weakv(S['h'][:, 8:].reshape(-1, Wd.shape[0]))[:2])
    h3.remove(); Xh = torch.cat(Xh); Vr = torch.cat([v[0] for v in Vh]); Vs = torch.cat([v[1] for v in Vh])
    tot = (Vr - Vr.mean(0)).pow(2).sum()
    r = dict(R2_linear=float(1 - (Vr - ((Xh - mx) @ A + mv)).pow(2).sum() / tot), R2_sign=float(1 - (Vr - Vs).pow(2).sum() / tot),
             R2_const_train_mean=float(1 - (Vr - mv).pow(2).sum() / tot))
    for k in ('zero', 'const', 'linear', 'sign', 'real'):
        MODE['k'] = k; t = 0.
        for j, b in enumerate(range(0, EV.shape[0], 10)):
            lp = torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1); t += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean())
        r[f'KL_{k}'] = t / len(LP0)
    MODE.clear(); h1.remove(); h2.remove()
    for k in ('const', 'linear', 'sign'): r[f'rec_{k}'] = 1 - r[f'KL_{k}'] / r['KL_zero']
    res[f'L{L}'] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
ls = list(res.values())
res['H_LIN'] = sum(x['rec_linear'] >= x['rec_sign'] - .05 for x in ls) >= 2; res['H_NL'] = sum(x['rec_sign'] > x['rec_linear'] + .10 for x in ls) >= 2
print(res['H_LIN'], res['H_NL']); json.dump(res, open(os.path.join(H, f'd1_{TAG}.json'), 'w'), indent=1)
