import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']; NAME = 'gpt2'
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
EV = seqs[100:160]; res = dict(model='gpt2')
for L in (2, 6, 10):
    sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
    W = downs[L].weight.float(); s = st[L]; S = {}
    def pre(mod, a): S['h'] = a[0].float()
    def sae_rec(v): mu = v.mean(-1, keepdim=True); return sae.decode(sae.encode(v - mu)) + mu
    MODE = {}
    def post(mod, a, o):
        if not MODE: return None
        h = S['h'][:, 8:]; weak = h.abs() < s['p90']; q = (h * weak) @ W; l = (h * ~weak) @ W
        qS = torch.where(weak, torch.where(h >= 0, s['mp'], s['mn']), torch.zeros_like(h)) @ W
        v = o[:, 8:].float(); k = MODE['k']
        if k == 'sae': r = sae_rec(v)
        elif k == 'saeq': r = sae_rec(v - q) + q
        elif k == 'saeqS': r = sae_rec(v - q) + qS
        elif k == 'sael': r = sae_rec(v - l) + l
        elif k == 'stats':
            e = v - sae_rec(v); qs = q[torch.randperm(q.shape[0])]
            for nm, x in (('q', q), ('l', l), ('qshuf', qs)):
                al = (e * x).sum() / (x * x).sum(); MODE.setdefault('R2_' + nm, []).append(float(1 - ((e - al * x) ** 2).sum() / (e ** 2).sum()))
            return None
        y = o.clone(); y[:, 8:] = r.to(o.dtype); return y
    h1 = downs[L].register_forward_pre_hook(pre); h2 = blocks[L].mlp.register_forward_hook(post)
    def kl(k):
        MODE.clear(); MODE['k'] = k; out = []
        with torch.no_grad():
            for r in range(0, EV.shape[0], 10):
                x = EV[r:r + 10].cuda(); MODE['k'] = None; MODE.clear(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
                MODE['k'] = k; lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
                if k != 'stats': out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
        return float(np.mean(out)) if out else None
    r = {k: kl(k) for k in ('sae', 'saeq', 'saeqS', 'sael')}
    MODE.clear(); MODE['k'] = 'stats'; R2 = {}
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10): m(EV[b:b + 10].cuda())
    for nm in ('q', 'l', 'qshuf'): r['R2_' + nm] = float(np.mean(MODE['R2_' + nm]))
    r['gain_saeq'] = 1 - r['saeq'] / r['sae']; r['gain_saeqS'] = 1 - r['saeqS'] / r['sae']; r['gain_sael'] = 1 - r['sael'] / r['sae']
    h1.remove(); h2.remove(); del sae; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'w45_gpt2.json'), 'w'), indent=1)
