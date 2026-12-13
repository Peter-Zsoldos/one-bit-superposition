import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']; NAME = 'gpt2'
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
torch.manual_seed(0); EV = seqs[100:300]; res = {}
def ridge(X, Y, lam=1e-1):
    X = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1); G = X.T @ X
    return torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(G.shape[0], device=X.device), X.T @ Y)
def pred(X, B): return torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1) @ B
def r2(Y, P): return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
for L in (2, 6, 10):
    with torch.no_grad():
        sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
        S = {}; h1 = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0])); h0 = blocks[L].mlp.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
        h2 = blocks[L].mlp.register_forward_hook(lambda mod, a, o: S.__setitem__('v', o))
        Vs, Hs, Xs = [], [], []
        for r in range(0, EV.shape[0], 10):
            m(EV[r:r + 10].cuda()); Vs.append(S['v'][:, 8:].reshape(-1, 768).float()); Hs.append(S['h'][:, 8:].reshape(-1, 3072).float()); Xs.append(S['x'][:, 8:].reshape(-1, 768).float())
        for h_ in (h0, h1, h2): h_.remove()
        V, Hh, X = torch.cat(Vs), torch.cat(Hs), torch.cat(Xs); mu = V.mean(-1, keepdim=True); Vc = V - mu
        E = torch.cat([Vc[i:i + 4096] - sae.decode(sae.encode(Vc[i:i + 4096])) for i in range(0, Vc.shape[0], 4096)])
        n = V.shape[0]; perm = torch.randperm(n, device=V.device); tr, te = perm[:int(.7 * n)], perm[int(.7 * n):]
        Bv = ridge(Vc[tr], E[tr]); En = E - pred(Vc, Bv)
        Rp = torch.randn(768, 3072, device=V.device) / 768 ** .5; Fr = torch.nn.functional.gelu(X @ Rp * 3)
        loud = Hh.abs() >= st[L]['p90']
        feats = dict(h=Hh, rand=Fr, signh=torch.sign(Hh), loudh=Hh * loud)
        r = dict(R2_e_from_v=r2(E[te], pred(Vc[te], Bv)))
        for k, F in feats.items():
            B = ridge(F[tr], En[tr]); r[f'R2_en_from_{k}'] = r2(En[te], pred(F[te], B))
        Bvh = ridge(torch.cat([Vc, Hh], 1)[tr], E[tr]); r['R2_e_from_vh'] = r2(E[te], pred(torch.cat([Vc, Hh], 1)[te], Bvh))
        del feats, Fr
    r['support'] = bool(r['R2_en_from_h'] >= .5 and r['R2_en_from_h'] - r['R2_en_from_rand'] >= .2)
    h1.remove(); del sae, V, Hh, X, E, En; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'w47_gpt2.json'), 'w'), indent=1)
