import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('# calibrate per-neuron')].replace('.cuda()', '')
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); L = 6; W = 16; EV = seqs[100:200]
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
ln = blocks[L].ln_2; fc = blocks[L].mlp.c_fc; Wg = ln.weight[:, None] * fc.weight
S = {}; h1 = ln.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0][:, 8:].float())); h2 = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].float()))
R, Hh = [], []
for b in range(0, EV.shape[0], 10): m(EV[b:b + 10]); R.append(S['r']); Hh.append(S['h'])
R, Hh = torch.cat(R), torch.cat(Hh)                                   # nseq x T x d
ns, T = R.shape[0], R.shape[1]
A = torch.cat([sae.encode(R.reshape(-1, 768)[i:i + 2048]) for i in range(0, ns * T, 2048)]).reshape(ns, T, -1) > 0     # active features
p90 = torch.quantile(Hh.reshape(-1, 3072)[torch.randperm(ns * T)[:20000]].abs(), .9, 0); loud = Hh >= p90
# window: neuron loud somewhere in t+-1..W (same position excluded)
lw = torch.zeros_like(loud)
for d in range(1, W + 1): lw[:, d:] |= loud[:, :-d]; lw[:, :-d] |= loud[:, d:]
lw &= ~loud                                                             # also exclude positions where n itself is loud
Af = A.reshape(-1, A.shape[-1]).float(); Lf = lw.reshape(-1, 3072).float(); N_ = Af.shape[0]
C = Af.T @ Lf; fa = Af.sum(0); la = Lf.sum(0)
lift = (C + 1) / (fa[:, None] * la[None, :] / N_ + 1)
Dd = sae.W_dec.float(); M = (Dd - Dd.mean(1, keepdim=True)) @ Wg     # 32k x 3072
loudf = loud.reshape(-1, 3072).float(); pref = ((Af.T @ loudf) * M).argsort(0, descending=True)[:20]
okf = fa >= 30; okn = torch.where(loudf.sum(0) >= 50)[0]
rho, rnull = [], []
for n in okn[torch.randperm(len(okn))[:800]].tolist():
    msk = okf.clone(); msk[pref[:, n]] = False; idx = torch.where(msk)[0]
    x, y = M[idx, n].numpy(), torch.log(lift[idx, n]).numpy()
    rho.append(spearmanr(x, y).correlation); rnull.append(spearmanr(x, np.random.permutation(y)).correlation)
res = dict(n_neurons=len(rho), n_features=int(okf.sum()), rho_median=float(np.nanmedian(rho)), rho_q25=float(np.nanpercentile(rho, 25)), rho_q75=float(np.nanpercentile(rho, 75)),
           null_median=float(np.nanmedian(rnull)), frac_neurons_rho_gt_01=float(np.mean(np.array(rho) > .1)))
res['A_semantic_lean'] = bool(res['rho_median'] >= .1 and res['rho_median'] - res['null_median'] >= .1)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 't1_gpt2_L6.json'), 'w'), indent=1)
