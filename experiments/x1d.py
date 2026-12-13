import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
torch.set_grad_enabled(False); DICT = os.environ.get('DICT', 'sae32'); EV = seqs[100:200]; res = {}; gelu = torch.nn.functional.gelu
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
for L in (2, 6, 10):
    if DICT == 'pca':
        SC = {}; hk0 = blocks[L].ln_2.register_forward_pre_hook(lambda mod, a: SC.__setitem__('r', a[0][:, 8:].reshape(-1, 768).float()))
        RC = []
        for b in range(0, 60, 10): m(seqs[b:b + 10].cuda()); RC.append(SC['r'])
        hk0.remove(); RC = torch.cat(RC); RC = (RC - RC.mean(1, keepdim=True)) / RC.std(1, keepdim=True)
        U = torch.linalg.eigh(torch.cov(RC.T))[1]                                                     # 768 x 768 orthonormal
        class _P:
            W_dec = U.T.contiguous(); b_dec = torch.zeros(768, device='cuda')
            def encode(self, r): return ((r - r.mean(1, keepdim=True)) / r.std(1, keepdim=True)) @ U
            def decode(self, a): raise RuntimeError
        sae = _P()
    else:
        sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-128k' if DICT == 'sae128' else 'gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
    ln = blocks[L].ln_2; fc = blocks[L].mlp.c_fc; Wg = ln.weight[:, None] * fc.weight; cst = ln.bias @ fc.weight + fc.bias      # z = ((r-mean)/std) @ Wg + cst
    Dd = sae.W_dec.float(); Dc = Dd - Dd.mean(1, keepdim=True); M = Dc @ Wg                                                       # 32k x 3072
    p90 = st[L]['p90']; S = {}
    hk = ln.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0][:, 8:].reshape(-1, 768).float()))
    R = []
    for b in range(0, 100, 10): m(EV[b:b + 10].cuda()); R.append(S['r'])
    hk.remove(); R = torch.cat(R)                                                                                                # tokens x 768
    # sanity: SAE linearity of decode
    A, rec = [], []
    for i in range(0, R.shape[0], 2048):
        a = sae.encode(R[i:i + 2048]); A.append(a)
        rec.append((a @ sae.W_dec.float() + sae.b_dec) * R[i:i + 2048].std(1, keepdim=True) + R[i:i + 2048].mean(1, keepdim=True) if DICT == 'pca' else sae.decode(a))
    A, rec = torch.cat(A), torch.cat(rec)
    mu_s = R.mean(1, keepdim=True); s_s = R.std(1, keepdim=True); lin_err = float((((A @ Dd + sae.b_dec) * s_s + mu_s) - rec).norm() / rec.norm())
    sd = (R - R.mean(1, keepdim=True)).pow(2).mean(1, keepdim=True).add(ln.eps).sqrt()
    Z = ((R - R.mean(1, keepdim=True)) / sd) @ Wg + cst; Zf = (A @ M) * s_s / sd; ZE = Z - cst - Zf                                     # feature part, bias+error part
    Hh = gelu(Z); loud = Hh.abs() >= p90; weak = ~loud
    # preferred features per neuron: total positive contribution over loud tokens
    contrib_loud = torch.zeros_like(M)
    for i in range(0, A.shape[0], 512):
        a = A[i:i + 512]; lo = loud[i:i + 512].float(); s = sd[i:i + 512] / s_s[i:i + 512]
        contrib_loud += ((a / s).T @ lo) * M                                                                                      # sum_t a_tf/s_t * lo_tn * M_fn
    r = dict(sae_linear_decode_relerr=lin_err)
    order = contrib_loud.argsort(0, descending=True)
    for k in (20,):
        Pm = torch.zeros_like(M); Pm.scatter_(0, order[:k], 1.)
        ZP = torch.cat([(A[i:i + 2048] @ (M * Pm)) for i in range(0, A.shape[0], 2048)]) * s_s / sd; ZN = Zf - ZP
        nn_ = torch.where(loud.sum(0) >= 20)[0][:1500]; zw = []
        out = dict(R2_P=[], R2_N=[], R2_E=[], sgnP=[], sgnN=[], sgnE=[])
        for n in nn_.tolist():
            w = weak[:, n]; y = Z[w, n]; c = y.mean()
            if w.sum() < 50: continue
            for key, part in (('P', ZP[w, n]), ('N', ZN[w, n]), ('E', ZE[w, n])):
                out['R2_' + key].append(r2(y, part - part.mean() + c)); out['sgn' + key].append(float((torch.sign(y) == torch.sign(part + (y - part).mean())).float().mean()))
        for kk, v in out.items(): r[f'k{k}_{kk}_median'] = float(np.median(v))
        if k == 20: ZP20, ZN20 = ZP, ZN
    # participation ratio of feature contributions, weak vs loud entries (sampled)
    idx = torch.randperm(A.shape[0], device=A.device)[:400]; nsel = torch.randint(0, 3072, (400,), device=A.device)
    C = (A[idx] * s_s[idx] / sd[idx]) * M[:, nsel].T; pr = C.abs().sum(1) ** 2 / (C ** 2).sum(1).clamp_min(1e-12); lw = loud[idx, nsel]
    r['PR_weak_median'] = float(pr[~lw].median()); r['PR_loud_median'] = float(pr[lw].median()) if lw.any() else None
    r['meanabs_weak_ZP'] = float(ZP20[weak].abs().mean()); r['meanabs_weak_ZN'] = float(ZN20[weak].abs().mean()); r['meanabs_weak_ZE'] = float(ZE[weak].abs().mean())
    del contrib_loud, order, Pm, M, A; torch.cuda.empty_cache()
    # causal: modify weak entries of z, per token (recomputed online through hooks on c_fc output)
    lps = []; KL = {}
    def run(mode):
        tot = 0.; cnt = 0; pos = {'i': 0}
        def h(mod, a, o):
            if mode == 'clean': return None
            z = o[:, 8:].float(); n_ = z.shape[0] * z.shape[1]; sl = slice(pos['i'], pos['i'] + n_); pos['i'] += n_
            zz = z.reshape(-1, 3072); hh = gelu(zz); wk = hh.abs() < p90
            if mode == 'zero': new = torch.where(wk, torch.full_like(zz, -1e4), zz)
            elif mode == 'sign':
                fill = torch.where(hh >= 0, st[L]['mp'], st[L]['mn']); new = None; y = o.clone(); g = torch.where(wk, fill, hh)
                return ('H', g)
            elif mode in ('shufN', 'shufP', 'shufNs'):
                P_ = ZP20 if mode == 'shufP' else ZN20; a_ = ALPHA if mode == 'shufNs' else 1.
                new = torch.where(wk, zz + a_ * (P_[PERM[sl]] - P_[sl]), zz)
            else:
                part = dict(noN=ZN20[sl], noP=ZP20[sl], noE=ZE[sl])[mode]; new = torch.where(wk, zz - part, zz)
            y = o.clone(); y[:, 8:] = new.reshape(z.shape).to(o.dtype); return y
        S2 = {}
        def fc_hook(mod, a, o):
            out = h(mod, a, o)
            if isinstance(out, tuple): S2['g'] = out[1]; return None
            return out
        def act_hook(mod, a, o):
            if 'g' in S2: y = o.clone(); y[:, 8:] = S2.pop('g').reshape(y[:, 8:].shape).to(o.dtype); return y
        h1 = fc.register_forward_hook(fc_hook); h2 = blocks[L].mlp.act.register_forward_hook(act_hook)
        for b in range(0, 100, 10):
            lp = torch.log_softmax(m(EV[b:b + 10].cuda()).logits.float()[:, 8:-1], -1)
            if mode == 'clean': lps.append(lp)
            else: tot += float((lps[b // 10].exp() * (lps[b // 10] - lp)).sum(-1).mean()); cnt += 1
        h1.remove(); h2.remove(); return tot / max(cnt, 1)
    from sklearn.metrics import roc_auc_score
    PERM = torch.randperm(ZN20.shape[0], device=ZN20.device); au = dict(N=[], P=[])
    for n in torch.randperm(3072)[:600].tolist():
        w = weak[:, n]; y = (Z[w, n] > 0).cpu().numpy()
        if y.sum() < 20 or (~y).sum() < 20: continue
        au['N'].append(roc_auc_score(y, ZN20[w, n].cpu().numpy())); au['P'].append(roc_auc_score(y, ZP20[w, n].cpu().numpy()))
    r['AUROC_sign_from_N_median'] = float(np.median(au['N'])); r['AUROC_sign_from_P_median'] = float(np.median(au['P'])); r['n_neurons_auroc'] = len(au['N'])
    r['std_weak_ZN'] = float(ZN20[weak].std()); r['std_weak_ZP'] = float(ZP20[weak].std())
    ALPHA = float(((ZP20[PERM] - ZP20)[weak]).std() / ((ZN20[PERM] - ZN20)[weak]).std()); r['alpha'] = ALPHA
    run('clean')
    for mode in ('shufNs', 'shufP'): KL[mode] = run(mode)
    r['KL'] = KL; r['N_over_P_equal_energy'] = KL['shufNs'] / KL['shufP']; r['H_INT'] = bool(r['k20_R2_N_median'] >= .5 and r['k20_R2_N_median'] > r['k20_R2_P_median'] and True)
    r['H_SAME'] = bool(r['k20_R2_P_median'] >= .5 and r['k20_R2_P_median'] > r['k20_R2_N_median'] and True)
    del ZP20, ZN20, ZE, Z, Hh, R, sae, lps; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, f'x1d_gpt2_{DICT}.json'), 'w'), indent=1)
