import os, sys, json, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1] if len(sys.argv) > 1 else 'gpt2'; sys.argv = [sys.argv[0], NAME]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')].replace('.cuda()', '')
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); CAL = seqs[0:60]; EV = seqs[100:160]; res = {}
def weak_write(h, s, Wd):            # write of the weak band under the 1-bit fill
    wk = h.abs() < s['p90']; fill = torch.where(h >= 0, s['mp'], s['mn']) * wk; return fill @ Wd, wk
nL = len(downs); dff = downs[0].weight.shape[0] if NAME == 'gpt2' else downs[0].weight.shape[1]
for L in [nL // 6, nL // 2, (5 * nL) // 6]:
    s = st[L]; Wd = downs[L].weight.float() if NAME == 'gpt2' else downs[L].weight.float().T
    S = {}; hk = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].float()))
    V = []
    for b in range(0, CAL.shape[0], 10): m(CAL[b:b + 10]); V.append(weak_write(S['h'][:, 8:].reshape(-1, dff), s, Wd)[0])
    hk.remove(); V = torch.cat(V); mu = V.mean(0); U, Sv, _ = torch.linalg.svd((V - mu).T, full_matrices=False)          # 768 x 768
    var = (Sv ** 2) / (Sv ** 2).sum(); res_L = dict(var_top1=float(var[:1].sum()), var_top16=float(var[:16].sum()), var_top64=float(var[:64].sum()))
    Q = torch.linalg.qr(torch.randn(Wd.shape[1], Wd.shape[1]))[0]
    MODE = {}
    def hook(mod, a):
        if not MODE: return None
        h = a[0].float(); vw, wk = weak_write(h.reshape(-1, dff), s, Wd); hl = (h.reshape(-1, dff) * ~wk)
        if MODE['k'] == 'zero': w = 0 * vw
        elif MODE['k'] == 'full': w = vw
        else:
            B = (U if MODE['b'] == 'pca' else Q)[:, :MODE['k']]; w = (vw - mu) @ B @ B.T + mu
        out = hl @ Wd + w                                            # replaces Wd-product; bias added by the module
        # feed through: return a modified input such that input @ Wd == out is impossible in general -> use forward hook instead
        S['out'] = out.reshape(h.shape[0], h.shape[1], -1); return None
    def fwd(mod, a, o):
        if not MODE: return None
        return (S['out'] + (downs[L].bias.float() if downs[L].bias is not None else 0)).to(o.dtype)
    h1 = downs[L].register_forward_pre_hook(hook); h2 = downs[L].register_forward_hook(fwd)
    LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1) for b in range(0, EV.shape[0], 10)]
    def kl():
        t = 0.
        for k, b in enumerate(range(0, EV.shape[0], 10)):
            lp = torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1); t += float((LP0[k].exp() * (LP0[k] - lp)).sum(-1).mean())
        return t / len(LP0)
    for k in ('zero', 'full', 1, 4, 16, 64, 256):
        for basis in (('pca', 'rand') if isinstance(k, int) else ('-',)):
            MODE.update(k=k, b=basis); res_L[f'KL_{k}_{basis}'] = kl()
    MODE.clear(); h1.remove(); h2.remove(); res[f'L{L}'] = res_L; print('L', L, json.dumps(res_L), flush=True)
json.dump(res, open(os.path.join(H, f't2_{TAG}.json'), 'w'), indent=1)
