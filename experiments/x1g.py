# X1 replication on a gated model: Gemma-2-2B (GeGLU) with Gemma Scope residual SAEs. Decompose gate g and up u pre-activations.
import os, sys, json, numpy as np, torch
from sae_lens import SAE
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'google/gemma-2-2b']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')].replace("'Llama'))", "'Llama', 'gemma'))")
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); EV = seqs[100:160]; res = {}; act = torch.nn.functional.gelu
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
for L in (6, 13, 20):
    sae = SAE.from_pretrained('gemma-scope-2b-pt-res-canonical', f'layer_{L - 1}/width_16k/canonical'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
    blk = blocks[L]; nrm = blk.pre_feedforward_layernorm; sel = torch.randperm(blk.mlp.gate_proj.weight.shape[0])[:2048].cuda()
    w1 = (1 + nrm.weight.float()); Gg = (w1[:, None] * blk.mlp.gate_proj.weight.float()[sel].T); Gu = (w1[:, None] * blk.mlp.up_proj.weight.float()[sel].T)
    S = {}; hks = [blk.register_forward_pre_hook(lambda mod, a, kw: S.__setitem__('r0', (a[0] if a else kw['hidden_states'])[:, 8:].float()), with_kwargs=True),
                   nrm.register_forward_pre_hook(lambda mod, a: S.__setitem__('r1', a[0][:, 8:].float())),
                   downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:][..., sel].float())),
                   blk.mlp.gate_proj.register_forward_hook(lambda mod, a, o: S.__setitem__('g', o[:, 8:][..., sel].float())),
                   blk.mlp.up_proj.register_forward_hook(lambda mod, a, o: S.__setitem__('u', o[:, 8:][..., sel].float()))]
    C = {k: [] for k in ('r0', 'r1', 'h', 'g', 'u')}
    for b in range(0, EV.shape[0], 5):
        m(EV[b:b + 5].cuda())
        for k in C: C[k].append(S[k].reshape(-1, S[k].shape[-1]))
    for h_ in hks: h_.remove()
    C = {k: torch.cat(v) for k, v in C.items()}; r0, r1, Hh, G, U = C['r0'], C['r1'], C['h'], C['g'], C['u']; del C
    kt = torch.rsqrt(r1.pow(2).mean(-1, keepdim=True) + nrm.eps)
    A = torch.cat([sae.encode(r0[i:i + 1024]) for i in range(0, r0.shape[0], 1024)]); Dd = sae.W_dec.float()
    feat = A @ Dd; E0 = r0 - feat; ATT = r1 - r0
    r = dict(check_g_relerr=float(((kt * (r1 @ Gg)) - G).norm() / G.norm()), sae_fvu=float(((r0 - torch.cat([sae.decode(A[i:i + 1024]) for i in range(0, A.shape[0], 1024)])) ** 2).sum() / ((r0 - r0.mean(0)) ** 2).sum()))
    p90 = st[L]['p90'][sel]; loud = Hh.abs() >= p90; weak = ~loud
    Mg = Dd @ Gg; Mu = Dd @ Gu
    contrib = ((A * kt).T @ loud.float()) * Mg                                   # 16k x 2048: contribution to gate on loud entries
    Pm = torch.zeros_like(Mg); Pm.scatter_(0, contrib.argsort(0, descending=True)[:20], 1.); del contrib
    out = {}
    for name, Mx, Gx, Y in (('gate', Mg, Gg, G), ('up', Mu, Gu, U)):
        Pp = kt * (A @ (Mx * Pm)); Nn = kt * (A @ Mx) - Pp; At = kt * (ATT @ Gx); Ee = kt * (E0 @ Gx)
        out[name] = dict(P=Pp, N=Nn, ATT=At, E=Ee)
        r[f'{name}_recon_relerr'] = float(((Pp + Nn + At + Ee) - Y).norm() / Y.norm())
        for part in ('P', 'N', 'ATT', 'E'):
            v = []
            for n in range(0, 2048, 4):
                w = weak[:, n]
                if w.sum() < 50: continue
                y = Y[w, n]; pp = out[name][part][w, n]; v.append(r2(y, pp - pp.mean() + y.mean()))
            r[f'{name}_R2_{part}_median'] = float(np.median(v))
    sg = torch.sign(act(G, approximate='tanh'))
    for part in ('P', 'N', 'ATT', 'E'):
        au = []
        for n in range(0, 2048, 4):
            w = weak[:, n]; y = (Hh[w, n] > 0).cpu().numpy()
            if y.sum() < 20 or (~y).sum() < 20: continue
            au.append(roc_auc_score(y, (sg[w, n] * out['up'][part][w, n]).cpu().numpy()))
        r[f'bit_AUROC_from_up_{part}_median'] = float(np.median(au))
    r['closed_frac_weak'] = float((G[weak] < 0).float().mean())
    del out, A, Mg, Mu, Pm, feat, E0, ATT, r0, r1, Hh, G, U, sae; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'x1g_gemma-2-2b.json'), 'w'), indent=1)
