import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('# calibrate per-neuron')]
src = src.replace("ids[:300 * 128]).view(300, 128)", "ids[:2400 * 128]).view(2400, 128)")
exec(src)
torch.set_grad_enabled(False); V = 50257; NS = 2400; TR = 1900   # sequences: 0-1899 fit, 1900-2399 held-out
X = seqs[:, 8:]; Xp = seqs[:, 7:-1]                                  # current and previous token per kept position
tok = X.reshape(-1).cuda(); prv = Xp.reshape(-1).cuda(); split = torch.arange(NS).repeat_interleave(X.shape[1]).cuda() < TR
def xent(y, m, keys):            # held-out cross-entropy (bits) of binary y given key table; m = mask of valid entries
    global out0
    out = torch.zeros(y.shape[1], device='cuda'); out0 = torch.zeros(y.shape[1], device='cuda')
    for j0 in range(0, y.shape[1], 512):
        yy = y[:, j0:j0 + 512].float(); mm = torch.ones_like(yy) if m is None else m[:, j0:j0 + 512].float(); tr = split[:, None].float() * mm; te = (~split)[:, None].float() * mm
        p0 = ((yy * tr).sum(0) + .5) / (tr.sum(0) + 1)
        if keys is None: p = p0.expand_as(yy)
        else:
            c1 = torch.zeros(V, yy.shape[1], device='cuda').index_add_(0, keys, yy * tr); cn = torch.zeros(V, yy.shape[1], device='cuda').index_add_(0, keys, tr)
            p = ((c1 + 2 * p0) / (cn + 2))[keys]
        if keys is not None and FMIN: te = te * (cn[keys] >= FMIN).float(); ll0 = -(yy * p0.clamp(1e-6, 1 - 1e-6).log2() + (1 - yy) * (1 - p0).clamp(1e-6, 1).log2()); out0[j0:j0 + 512] = (ll0 * te).sum(0) / te.sum(0).clamp_min(1)
        p = p.clamp(1e-6, 1 - 1e-6); ll = -(yy * p.log2() + (1 - yy) * (1 - p).log2())
        out[j0:j0 + 512] = (ll * te).sum(0) / te.sum(0).clamp_min(1)
    return out
FMIN = int(os.environ.get('FMIN', 100)); res = {}
for L in range(0, 12, 2):
    S = {}; hk = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].reshape(-1, 3072).half()))
    Hs = []
    for b in range(0, NS, 40): m(seqs[b:b + 40].cuda()); Hs.append(S['h'])
    hk.remove(); Hh = torch.cat(Hs); del Hs
    p90 = torch.quantile(Hh[torch.randperm(Hh.shape[0])[:20000]].float().abs(), .9, 0).half(); weak = Hh.abs() < p90
    bit = Hh > 0; loud = Hh >= p90; del Hh
    r = {}
    for name, y, msk in (('weakbit', bit, weak), ('loudfire', loud, None)):
        Ht = xent(y, msk, tok); H0 = out0.clone(); Hp = Ht
        ok = H0 > .05
        cf = (Ht / H0)[ok]; pf = (Hp / H0)[ok]
        r[name] = dict(n_neurons=int(ok.sum()), H0_median=float(H0[ok].median()), context_frac_median=float(cf.median()), context_frac_q25=float(cf.quantile(.25)), context_frac_q75=float(cf.quantile(.75)),
                       prev_frac_median=float(pf.median()), frac_neurons_context_gt_half=float((cf > .5).float().mean()), frac_neurons_token_static=float((cf < .2).float().mean()))
        pass
    del weak, bit, loud; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 's1b_gpt2.json'), 'w'), indent=1)
