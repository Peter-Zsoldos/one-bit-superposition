import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
nL = len(downs); EV = seqs[100:160]
Wd = [(d.weight.T if hasattr(d, 'nf') else d.weight).float() for d in downs]       # d_model x d_ff  (GPT-2 Conv1D weight is d_ff x d_model)
Wd = [w if w.shape[1] == st[i]['p90'].shape[0] else w.T for i, w in enumerate(Wd)]
NONORM = bool(os.environ.get('NONORM')); TAG = TAG + ('_nonorm' if NONORM else '')
IMP = [((st[i]['mp'] - st[i]['mn']).abs() * (1 if NONORM else Wd[i].norm(dim=0))) for i in range(nL)]
CM = [None] * nL   # per-neuron constant (weak mean) from calibration
acc = [[] for _ in range(nL)]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu()), None)[-1]) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].cuda())
for h_ in hk: h_.remove()
for i in range(nL):
    A = torch.cat(acc[i]).float().cuda(); acc[i] = None; w = A.abs() < st[i]['p90']; CM[i] = (A * w).sum(0) / w.sum(0).clamp_min(1)
    QQ = torch.quantile(A.abs()[w][:200000].float(), .75) if w.any() else torch.tensor(0.); st[i]['q75'] = float(QQ)
G = torch.Generator(device='cuda').manual_seed(0)
def mk(i, kind, par):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']; pos = v >= 0
        if kind == 'TRANS':
            B, T, D = v.shape; q = torch.where(weak, v, torch.zeros_like(v)).reshape(B * T, D); qn = torch.nn.functional.normalize(q, dim=-1)
            if par == 'NN':
                sim = qn @ qn.T; idx = torch.arange(B * T, device=v.device); sim[(idx[:, None] // T == idx[None, :] // T) & ((idx[:, None] - idx[None, :]).abs() <= 2)] = -2
                src_ = sim.argmax(1)
            else: src_ = torch.randint(0, B * T, (B * T,), device=v.device, generator=G)
            pos = pos.reshape(B * T, D)[src_].view_as(v)
        if kind == 'FLIP': pos = torch.where(torch.rand(v.shape, device=v.device, generator=G) < par, ~pos, pos)
        S = torch.where(pos, s['mp'], s['mn'])
        if kind in ('KEEP', 'KEEPTOP'):
            n = v.shape[-1]; k = int(par * n)
            sel = torch.randperm(n, device=v.device, generator=G)[:k] if kind == 'KEEP' else IMP[i].topk(k).indices
            msk = torch.zeros(n, dtype=torch.bool, device=v.device); msk[sel] = True; f = torch.where(msk, S, CM[i].expand_as(v))
        elif kind == 'CONST': f = CM[i].expand_as(v)
        elif kind == 'NEARQ': f = torch.where(v.abs() > s['q75'], v, S)
        else: f = S
        nv = torch.where(weak, f, v); y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def kl(kind, par=None):
    out = []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            hs = [d.register_forward_pre_hook(mk(i, kind, par)) for i, d in enumerate(downs)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            for h_ in hs: h_.remove()
            out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
    return float(np.mean(out))
res = dict(model=NAME, base=kl('BASE'), const=kl('CONST'), nearq=kl('NEARQ'))
print('base', res['base'], 'const', res['const'], 'nearq', res['nearq'], flush=True)
res['flip'] = {p: kl('FLIP', p) for p in (.05, .1, .2, .5)}; print('flip', res['flip'], flush=True)
res['keep'] = {f: kl('KEEP', f) for f in (.1, .25, .5)}; res['keeptop'] = {f: kl('KEEPTOP', f) for f in (.1, .25, .5)}; print('keep', res['keep'], 'top', res['keeptop'], flush=True)
res['trans_nn'] = kl('TRANS', 'NN'); res['trans_rnd'] = kl('TRANS', 'RND'); print('trans nn', res['trans_nn'], 'rnd', res['trans_rnd'], flush=True)
ps = np.array([0, .05, .1, .2, .5]); ys = np.array([res['base']] + [res['flip'][p] for p in (.05, .1, .2, .5)])
co = np.polyfit(ps, ys, 1); res['flip_R2'] = float(1 - ((ys - np.polyval(co, ps)) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())
gain = res['const'] - res['base']; res['keeptop_minus_keep_share'] = {f: (res['keep'][f] - res['keeptop'][f]) / gain for f in (.1, .25, .5)}
res['nn_recovery'] = (res['trans_rnd'] - res['trans_nn']) / max(res['trans_rnd'] - res['base'], 1e-9)
print(json.dumps({k: res[k] for k in ('flip_R2', 'keeptop_minus_keep_share', 'nn_recovery')}, indent=1)); json.dump(res, open(os.path.join(H, f'w38_{TAG}.json'), 'w'), indent=1)
