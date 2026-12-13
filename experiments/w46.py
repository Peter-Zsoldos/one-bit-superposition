import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']; NAME = 'gpt2'
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
EV = seqs[100:200]; res = {}
for L in (2, 6, 10):
    sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
    W = downs[L].weight.float(); wn2 = (W ** 2).sum(1); s = st[L]; S = {}; ON = {'p': False}
    h1 = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].float()))
    def post(mod, a, o):
        if not ON['p']: return None
        v = o[:, 8:].float(); mu = v.mean(-1, keepdim=True); y = o.clone(); y[:, 8:] = (sae.decode(sae.encode(v - mu)) + mu).to(o.dtype); return y
    h2 = blocks[L].mlp.register_forward_hook(post)
    KL, OV, NL, NV = [], [], [], []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); ON['p'] = False; lg = m(x).logits.float()[:, 8:-1]; lp0 = torch.log_softmax(lg, -1)
            h = S['h'][:, 8:-1]; loud = h.abs() >= s['p90']; hl = h * loud; s1 = ((hl @ W) ** 2).sum(-1); s2 = (hl ** 2) @ wn2
            OV.append(((s1 - s2) / s2.clamp_min(1e-9)).flatten().cpu()); NL.append(loud.sum(-1).flatten().float().cpu()); NV.append((h @ W).norm(dim=-1).flatten().cpu())
            ON['p'] = True; lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); KL.append((lp0.exp() * (lp0 - lp)).sum(-1).flatten().cpu())
    KL, OV, NL, NV = (torch.cat(t).numpy() for t in (KL, OV, NL, NV))
    torch.set_grad_enabled(False); W = W.detach(); D = sae.W_dec.detach().float(); D = D / D.norm(dim=1, keepdim=True); Wn = W / W.norm(dim=1, keepdim=True)
    mc = torch.cat([(D[i:i + 4096] @ Wn.T).abs().max(1).values for i in range(0, D.shape[0], 4096)]).cpu().numpy()
    Rr = torch.randn(4096, W.shape[1], device=W.device); Rr = Rr / Rr.norm(dim=1, keepdim=True); mr = (Rr @ Wn.T).abs().max(1).values.cpu().numpy()
    r = dict(rho_KL_absO=float(spearmanr(KL, np.abs(OV)).correlation), rho_KL_O=float(spearmanr(KL, OV).correlation), rho_KL_norm=float(spearmanr(KL, NV).correlation), rho_KL_nloud=float(spearmanr(KL, NL).correlation),
             dec_align_gt90=float((mc > .9).mean()), dec_align_gt70=float((mc > .7).mean()), dec_align_median=float(np.median(mc)), rand_align_median=float(np.median(mr)), rand_gt70=float((mr > .7).mean()))
    h1.remove(); h2.remove(); del sae; torch.cuda.empty_cache(); res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'w46_gpt2.json'), 'w'), indent=1)
