import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; sys.argv = [sys.argv[0], NAME]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')])
torch.set_grad_enabled(False); EV = seqs[100:180].cuda(); res = {}
LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1) for b in range(0, EV.shape[0], 10)]
nL = len(blocks)
LN1 = lambda b: b.ln_1 if hasattr(b, 'ln_1') else b.input_layernorm
LN2 = lambda b: b.ln_2 if hasattr(b, 'ln_2') else b.post_attention_layernorm
for L in (nL // 6, nL // 2):
    s = st[L]; W = {}
    def grab(mod, a):
        h = a[0]; q = h.abs() < s['p90']; fill = torch.where(h >= 0, s['mp'], s['mn']) * q
        v = ((h * q) if PART == 'all' else (fill if PART == 'const' else h * q - fill)).to(h.dtype)
        Wt = downs[L].weight; W['w'] = v @ Wt if Wt.shape[0] == v.shape[-1] else torch.nn.functional.linear(v, Wt)
    def kl(paths):
        t = 0.
        for j, b in enumerate(range(0, EV.shape[0], 10)):
            x = EV[b:b + 10]; hk = [downs[L].register_forward_pre_hook(grab)]
            if 'all' in paths:
                hk.append(downs[L].register_forward_hook(lambda mod, a, o: o - W['w']))
            else:
                for l2 in range(L + 1, len(blocks)):
                    if 'attn' in paths: hk.append(LN1(blocks[l2]).register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
                    if 'mlp' in paths: hk.append(LN2(blocks[l2]).register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
                if 'unembed' in paths: hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: (a[0] - W['w'],)))
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); [h_.remove() for h_ in hk]
            t += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean())
        return t / len(LP0)
    r = {}
    for PART in ('const', 'vary'):
        for p in (('all',), ('attn',), ('mlp',)): r[PART + '_' + p[0]] = kl(p)
    res[f'L{L}'] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(H, f"z4g_{NAME.split('/')[-1]}.json"), 'w'), indent=1)
