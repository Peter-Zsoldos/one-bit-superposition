import os, sys, json, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')].replace('.cuda()', ''))
torch.set_grad_enabled(False); EV = seqs[100:220]; res = {}; nL = len(blocks)
for L in (2, 6):
    s = st[L]; KL = dict(loud=0., quiet=0., all=0., attn_only_ref=0.); nb = 0
    for b in range(0, EV.shape[0], 10):
        x = EV[b:b + 10]; C = {}; P = {}
        hs = [downs[l].register_forward_pre_hook(lambda mod, a, l=l: C.__setitem__(l, a[0].clone())) for l in range(L + 1, nL)]
        lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); [h_.remove() for h_ in hs]
        def vary(mod, a):
            h = a[0]; q = h.abs() < s['p90']; fill = torch.where(h >= 0, s['mp'], s['mn']) * q
            return mod.weight.new_zeros(1) if False else None
        W = {}
        def grab(mod, a):
            h = a[0]; q = h.abs() < s['p90']; W['v'] = (h * q - torch.where(h >= 0, s['mp'], s['mn']) * q) @ downs[L].weight
        hk = [downs[L].register_forward_pre_hook(grab), downs[L].register_forward_hook(lambda mod, a, o: o - W['v'])]
        hk += [downs[l].register_forward_pre_hook(lambda mod, a, l=l: P.__setitem__(l, a[0].clone())) for l in range(L + 1, nL)]
        m(x); [h_.remove() for h_ in hk]
        def run(mode):
            def sub(mod, a, l):
                hc = C[l]; loud = hc.abs() >= st[l]['p90']; mask = loud if mode == 'loud' else (~loud if mode == 'quiet' else torch.ones_like(loud))
                return (torch.where(mask, P[l], a[0]),)
            hh = [downs[l].register_forward_pre_hook(lambda mod, a, l=l: sub(mod, a, l)) for l in range(L + 1, nL)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); [h_.remove() for h_ in hh]
            return float((lp0.exp() * (lp0 - lp)).sum(-1).mean())
        for k in ('loud', 'quiet', 'all'): KL[k] += run(k)
        nb += 1
    KL = {k: v / nb for k, v in KL.items() if k != 'attn_only_ref'}
    r = dict(KL=KL, loud_share=KL['loud'] / KL['all'], quiet_share=KL['quiet'] / KL['all'])
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'z5_gpt2.json'), 'w'), indent=1)
