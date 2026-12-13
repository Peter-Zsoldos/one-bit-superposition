import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
Q = json.load(open(os.path.join(H, f'w22b_{TAG}.json')))['q_matched']
nL = len(downs); dff = st[0]['p90'].shape[0]; g = torch.Generator().manual_seed(0)
half = torch.rand(nL, dff, generator=g) < .5          # neuron split A / B
def lesion(kind, q, part):
    def mk(i):
        s = st[i]; msk = (half[i] if part == 'A' else ~half[i]).cuda() if part else torch.ones(dff, dtype=torch.bool, device='cuda')
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); strong = v.abs() >= s['p90']; sm = torch.where(v >= 0, s['mp'], s['mn'])
            if kind == 'bg': nv = torch.where(~strong & msk, sm, v)
            else: nv = torch.where(strong & msk & (torch.rand_like(v) < q), sm, v)
            x = x.clone(); x[:, 8:] = nv.to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    return [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)]
EV = seqs[100:300]
def losses(kind=None, q=0., part=None, seed=1):
    hs = lesion(kind, q, part) if kind else []; out = []; torch.manual_seed(seed)
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]
            out.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='none').cpu())
    for h in hs: h.remove()
    return torch.cat(out).numpy()
base = losses(); D = {}
for kind in ('bg', 'hd'):
    for part in ('A', 'B'):
        D[kind + part] = losses(kind, Q, part) - base; print(kind + part, round(float(D[kind + part].mean()), 4), flush=True)
D['bg'] = losses('bg', Q) - base; D['hd'] = losses('hd', Q) - base
D['hdA2'] = losses('hd', Q, 'A', seed=7) - base      # same neurons, different random strong-firing draw (sampling noise)
r = lambda a, b: float(np.corrcoef(D[a], D[b])[0, 1])
res = dict(q=Q, mean={k: float(v.mean()) for k, v in D.items()}, within_bg=r('bgA', 'bgB'), within_hd=r('hdA', 'hdB'), cross_A=r('bgA', 'hdA'), cross_B=r('bgB', 'hdB'), cross_AB=r('bgA', 'hdB'), full_bg_hd=r('bg', 'hd'), hd_resample=r('hdA', 'hdA2'))
ceil = min(res['within_bg'], res['within_hd']); cross = np.mean([res['cross_A'], res['cross_B'], res['cross_AB']])
res['cross_over_ceiling'] = float(cross / ceil); res['supported'] = bool(cross >= .8 * ceil); res['rejected'] = bool(cross <= .5 * ceil)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w24_{TAG}.json'), 'w'), indent=1)
