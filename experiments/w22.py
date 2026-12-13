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
for kind, q in (('background', 0.), ('headline', Q)):
    les = logits(kind, q); dce_all, dce_same, kl_all, kl_T = 0., 0., [], []; n = 0; i0 = 0
    for c, l in zip(clean, les):
        c = c.cuda().float(); l = l.cuda().float(); yy = y[i0:i0 + c.shape[0]].cuda(); i0 += c.shape[0]
        d = (-l.gather(1, yy[:, None]) + c.gather(1, yy[:, None]))[:, 0]; same = c.argmax(-1) == l.argmax(-1)
        dce_all += float(d.sum()); dce_same += float(d[same].sum()); n += c.shape[0]
        pc = c.exp(); kl = (pc * (c - l)).sum(-1); kl_all.append(kl.cpu())
        best = kl.clone()
        for T in Ts:
            lt = torch.log_softmax(l / T, -1); best = torch.minimum(best, (pc * (c - lt)).sum(-1))
        kl_T.append(best.cpu())
    kl_all = torch.cat(kl_all); kl_T = torch.cat(kl_T)
    res[kind] = dict(dCE=dce_all / n, share_dCE_unchanged_top1=dce_same / dce_all, KL=float(kl_all.mean()), share_KL_removed_by_temperature=float(1 - kl_T.mean() / kl_all.mean()))
    print(kind, res[kind], flush=True)
b, h = res['background'], res['headline']
res['supported'] = bool(b['share_dCE_unchanged_top1'] >= .7 and b['share_KL_removed_by_temperature'] >= .5 and h['share_dCE_unchanged_top1'] <= .5 and h['share_KL_removed_by_temperature'] <= .25)
res['rejected'] = bool(abs(b['share_dCE_unchanged_top1'] - h['share_dCE_unchanged_top1']) < .15 and abs(b['share_KL_removed_by_temperature'] - h['share_KL_removed_by_temperature']) < .15)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w22_{TAG}.json'), 'w'), indent=1)
