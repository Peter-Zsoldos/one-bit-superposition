import os, sys, json, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')].replace('.cuda()', ''))
torch.set_grad_enabled(False); EV = seqs[100:220]; res = {}
LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1) for b in range(0, EV.shape[0], 10)]
for L in (2, 6):
    s = st[L]; W = {}
    def grab(mod, a): h = a[0]; q = h.abs() < s['p90']; W['w'] = (h * q) @ downs[L].weight
    def kl(paths):
        t = 0.
        for j, b in enumerate(range(0, EV.shape[0], 10)):
            x = EV[b:b + 10]; hk = [downs[L].register_forward_pre_hook(grab)]
            if 'all' in paths:
                hk.append(downs[L].register_forward_hook(lambda mod, a, o: o - W['w']))
            else:
                for l2 in range(L + 1, len(blocks)):
                    if 'attn' in paths: hk.append(blocks[l2].ln_1.register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
                    if 'mlp' in paths: hk.append(blocks[l2].ln_2.register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
                if 'unembed' in paths: hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); [h_.remove() for h_ in hk]
            t += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean())
        return t / len(LP0)
    r = {p: kl(p) for p in (('all',), ('attn',), ('mlp',), ('unembed',), ('attn', 'mlp', 'unembed'))}
    r = {'+'.join(k): v for k, v in r.items()}; r['share_attn'] = r['attn'] / r['all']; r['share_mlp'] = r['mlp'] / r['all']; r['share_unembed'] = r['unembed'] / r['all']
    res[f'L{L}'] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(H, 'z4_gpt2.json'), 'w'), indent=1)
