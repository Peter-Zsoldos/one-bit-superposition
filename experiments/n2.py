import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')])
torch.set_grad_enabled(False); EV = seqs[100:220].cuda(); acts = [b.mlp.act for b in blocks]; res = {}
LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits.float()[:, 8:-1], -1) for b in range(0, EV.shape[0], 10)]
def gelu(z): return 0.5 * z * (1 + torch.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))
def dgelu(z):
    t = torch.tanh(0.7978845608 * (z + 0.044715 * z ** 3)); return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * z * z)
for L in (2, 6):
    s = st[L]; ST = {}
    def lesion(mod, a): h = a[0]; return (torch.where(h.abs() < s['p90'], torch.zeros_like(h), h),)
    def rec(mod, a, o, i): ST[i] = a[0].detach()
    def lin(mod, a, o, i): zc = ST[i]; return gelu(zc) + dgelu(zc) * (a[0] - zc)
    def kl_run(linearise):
        t = 0.
        for j, b in enumerate(range(0, EV.shape[0], 10)):
            x = EV[b:b + 10]
            hs = [acts[i].register_forward_hook(lambda mod, a, o, i=i: rec(mod, a, o, i)) for i in range(L + 1, len(acts))]
            m(x); [h_.remove() for h_ in hs]
            hk = [downs[L].register_forward_pre_hook(lesion)]
            if linearise: hk += [acts[i].register_forward_hook(lambda mod, a, o, i=i: lin(mod, a, o, i)) for i in range(L + 1, len(acts))]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); [h_.remove() for h_ in hk]
            t += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean())
        return t / len(LP0)
    r = dict(KL_true=kl_run(False), KL_linearised=kl_run(True)); r['ratio'] = r['KL_linearised'] / r['KL_true']
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
res['supported'] = all(res[k]['ratio'] <= .5 for k in res); print(res['supported']); json.dump(res, open(os.path.join(H, 'n2_gpt2.json'), 'w'), indent=1)
