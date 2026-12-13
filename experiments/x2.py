import os, sys, json, numpy as np, torch, random
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'gpt2'; sys.argv = [sys.argv[0], NAME]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
torch.set_grad_enabled(False); random.seed(0); EV = seqs[100:300]; B = 20; res = {}
nL = len(downs); LAYERS = [nL // 6, nL // 2, (5 * nL) // 6]
for L in LAYERS:
    s = st[L]; KL = dict(own=0., same=0., rand=0.); agree = dict(same=[], rand=[]); ndon = 0; ntot = 0; nb = 0
    for b0 in range(0, EV.shape[0], B):
        x = EV[b0:b0 + B].cuda(); S = {}
        hk = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].clone()))
        lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); hk.remove(); h0 = S['h']                       # B x T x d_ff
        T = x.shape[1]; where = {}
        for i in range(B):
            for t in range(8, T): where.setdefault(int(x[i, t]), []).append((i, t))
        si, st_, di, dt, ri, rt = [], [], [], [], [], []
        for v, lst in where.items():
            for (i, t) in lst:
                c = [(j, u) for (j, u) in lst if j != i]
                if not c: continue
                j, u = random.choice(c); si.append(i); st_.append(t); di.append(j); dt.append(u)
                while True:
                    j2, u2 = random.randrange(B), random.randrange(8, T)
                    if j2 != i and int(x[j2, u2]) != v: break
                ri.append(j2); rt.append(u2)
        ndon += len(si); ntot += B * (T - 8)
        si, st_, di, dt, ri, rt = (torch.tensor(a, device='cuda') for a in (si, st_, di, dt, ri, rt))
        hr = h0[si, st_].float(); wk = hr.abs() < s['p90']
        for key, (a, bb) in (('same', (di, dt)), ('rand', (ri, rt))):
            hd = h0[a, bb].float(); agree[key].append(float(((hd > 0) == (hr > 0))[wk].float().mean()))
        def run(cond):
            def hook(mod, a):
                h = a[0].clone(); hf = h.float(); wkall = hf.abs() < s['p90']
                fill = torch.where(hf >= 0, s['mp'], s['mn']); new = torch.where(wkall, fill, hf)
                if cond != 'own':
                    a_, b_ = (di, dt) if cond == 'same' else (ri, rt)
                    donor = h0[a_, b_].float(); rec = new[si, st_]; wkr = hf[si, st_].abs() < s['p90']
                    dfill = torch.where(donor >= 0, s['mp'], s['mn']); new[si, st_] = torch.where(wkr, dfill, rec)
                return (new.to(h.dtype),) + tuple(a[1:])
            hk2 = downs[L].register_forward_pre_hook(hook); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); hk2.remove()
            return float((lp0.exp() * (lp0 - lp)).sum(-1).mean())
        for c in KL: KL[c] += run(c)
        nb += 1
    KL = {k: v / nb for k, v in KL.items()}
    r = dict(KL=KL, context_share=(KL['same'] - KL['own']) / max(KL['rand'] - KL['own'], 1e-9), frac_positions_with_donor=ndon / ntot,
             sign_agree_same=float(np.mean(agree['same'])), sign_agree_rand=float(np.mean(agree['rand'])))
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, f'x2_{TAG}.json'), 'w'), indent=1)
