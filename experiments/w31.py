import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('st = [dict() for _ in downs]')]
exec(src)
EV = seqs[100:300]; nL = len(blocks); SAVE = {}; REC = {}
def act_of(b, z):
    if hasattr(b.mlp, 'c_fc'): return b.mlp.act(b.mlp.c_fc(z))
    if hasattr(b.mlp, 'gate_proj'): return b.mlp.act_fn(b.mlp.gate_proj(z)) * b.mlp.up_proj(z)
    return b.mlp.act(b.mlp.dense_h_to_4h(z))
dff = downs[0].weight.shape[0] if hasattr(downs[0], 'nf') else downs[0].weight.shape[1]
SEL = {i: torch.randperm(dff, generator=torch.Generator().manual_seed(i))[:min(1024, dff)].cuda() for i in range(nL)}
hs = []
for i, b in enumerate(blocks):
    hs.append(b.register_forward_pre_hook(lambda mod, a, kw, i=i: SAVE.__setitem__(i, (a[0] if a else kw['hidden_states'])), with_kwargs=True))
    if hasattr(b, 'ln_2'):
        def f(mod, a, i=i, b=b):
            with torch.no_grad(): REC.setdefault(i, []).append((act_of(b, a[0])[:, 8:, SEL[i]].float().cpu().half(), act_of(b, b.ln_2(SAVE[i]))[:, 8:, SEL[i]].float().cpu().half()))
        hs.append(b.mlp.register_forward_pre_hook(f))
    else:
        olmo = not hasattr(b, 'input_layernorm')
        def f(mod, a, i=i, b=b, olmo=olmo):
            z0 = SAVE[i] if olmo else b.post_attention_layernorm(SAVE[i])
            with torch.no_grad(): REC.setdefault(i, []).append((act_of(b, a[0])[:, 8:, SEL[i]].float().cpu().half(), act_of(b, z0)[:, 8:, SEL[i]].float().cpu().half()))
        hs.append(b.mlp.register_forward_pre_hook(f))
with torch.no_grad():
    for r in range(0, EV.shape[0], 10): m(EV[r:r + 10].cuda())
for h in hs: h.remove()
tokc = EV[:, 8:].reshape(-1); uniq, inv = torch.unique(tokc, return_inverse=True); cnt = torch.bincount(inv).float()
def eta2(A):              # A: N x d
    A = A.float(); mu = A.mean(0); tot = ((A - mu) ** 2).sum(0)
    S = torch.zeros(len(uniq), A.shape[1]).index_add_(0, inv, A); M = S / cnt[:, None]
    btw = (cnt[:, None] * (M - mu) ** 2).sum(0); return (btw / tot.clamp_min(1e-9))
def diversity(A, k=200):
    top = A.float().topk(k, 0).indices      # k x d
    return torch.tensor([len(torch.unique(tokc[top[:, j]])) for j in range(A.shape[1])]).float()
res = dict(model=NAME, layers=[])
for i in range(nL):
    F = torch.cat([x[0] for x in REC[i]]).reshape(-1, REC[i][0][0].shape[-1]); N0 = torch.cat([x[1] for x in REC[i]]).reshape(-1, REC[i][0][1].shape[-1])
    e1, e0 = eta2(F), eta2(N0); d1, d0 = diversity(F), diversity(N0)
    res['layers'].append(dict(eta2_full=float(e1.mean()), eta2_noatt=float(e0.mean()), div_full=float(d1.mean()), div_noatt=float(d0.mean()), act_corr=float(torch.nn.functional.cosine_similarity((F - F.mean(0)).T.float(), (N0 - N0.mean(0)).T.float()).mean())))
    print(i, res['layers'][-1], flush=True)
L = res['layers']; g = np.mean([l['eta2_noatt'] - l['eta2_full'] for l in L]); dv = np.mean([1 - l['div_noatt'] / l['div_full'] for l in L])
res.update(eta2_gain=float(g), diversity_drop=float(dv), supported=bool(g >= .10 and dv >= .2), rejected=bool(g < .03))
print(json.dumps({k: v for k, v in res.items() if k != 'layers'}, indent=1)); json.dump(res, open(os.path.join(H, f'w31_{TAG}.json'), 'w'), indent=1)
