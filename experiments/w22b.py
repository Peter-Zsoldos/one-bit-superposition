import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; Q = {'gpt2': .2, 'pythia-160m': .1}[TAG]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('EV = seqs[100:300]')]
exec(src)
EV = seqs[100:220]
def logits(kind=None, q=0.):
    hs = lesion(kind, q) if kind else []; out = []; torch.manual_seed(1)
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].cuda(); lg = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); out.append(lg.reshape(-1, lg.shape[-1]).half().cpu())
    for h in hs: h.remove()
    return out
Ts = torch.exp(torch.linspace(np.log(.25), np.log(4), 25)).cuda()
y = EV[:, 9:].reshape(-1)
clean = logits(); res = {}
def dce_of(kind, q):
    les = logits(kind, q); tot = 0.; n = 0; i0 = 0
    for c, l in zip(clean, les):
        yy = y[i0:i0 + c.shape[0]]; i0 += c.shape[0]; tot += float((-l.float().gather(1, yy[:, None]) + c.float().gather(1, yy[:, None])).sum()); n += c.shape[0]
    return tot / n
target = dce_of('background', 0.); lo_, hi_ = 0.01, 0.9
for _ in range(7):
    mid_ = (lo_ + hi_) / 2; d_ = dce_of('headline', mid_); print('calib q', round(mid_, 3), round(d_, 4), 'target', round(target, 4), flush=True)
    if d_ < target: lo_ = mid_
    else: hi_ = mid_
Q = (lo_ + hi_) / 2; res['q_matched'] = Q
bins = [(1, 1), (2, 10), (11, 100), (101, 10 ** 9)]
for kind, q in (('background', 0.), ('headline', Q)):
    les = logits(kind, q); tot = torch.zeros(len(bins)); i0 = 0; ktop = 0.; kall = 0.
    for c, l in zip(clean, les):
        c = c.cuda().float(); l = l.cuda().float(); yy = y[i0:i0 + c.shape[0]].cuda(); i0 += c.shape[0]
        d = (-l.gather(1, yy[:, None]) + c.gather(1, yy[:, None]))[:, 0]
        rank = (c > c.gather(1, yy[:, None])).sum(1) + 1
        for j, (lo, hi) in enumerate(bins): tot[j] += float(d[(rank >= lo) & (rank <= hi)].sum())
        pc = c.exp(); kl = pc * (c - l); top = c.argmax(-1); ktop += float(kl.gather(1, top[:, None]).sum()); kall += float(kl.sum())
    res[kind] = dict(dCE_share_by_target_rank={f'{lo}-{hi}': float(tot[j] / tot.sum()) for j, (lo, hi) in enumerate(bins)}, KL_share_on_clean_top1=ktop / kall)
    print(kind, res[kind], flush=True)
b, h = res['background']['dCE_share_by_target_rank'], res['headline']['dCE_share_by_target_rank']
mid = lambda r: r['2-10'] + r['11-100']
res['supported'] = bool(mid(b) - mid(h) >= .15 and h['1-1'] - b['1-1'] >= .15)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w22b_{TAG}.json'), 'w'), indent=1)
