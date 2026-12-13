import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000])['input_ids']; seqs = torch.tensor(ids[:400 * 128]).view(400, 128)
mlp = m.transformer.h[L].mlp; Wout = mlp.c_proj.weight.detach().float(); bout = mlp.c_proj.bias.detach().float(); cap = {}
h1 = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); h2 = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach()))
A, X = [], []
with torch.no_grad():
    for b in range(0, 350, 10): m(seqs[b:b + 10].cuda()); A.append(cap['a'][:, 8:].reshape(-1, 3072).half().cpu()); X.append(cap['x'][:, 8:].reshape(-1, 768).half().cpu())
A = torch.cat(A).float(); X = torch.cat(X).float(); N = A.shape[0]; print('tokens', N, flush=True)
p90 = torch.quantile(A[:20000].abs(), .9, 0); strong = A.abs() >= p90
pos = (A >= 0) & ~strong; neg = (A < 0) & ~strong
mpos = (A * pos).sum(0) / pos.sum(0).clamp_min(1); mneg = (A * neg).sum(0) / neg.sum(0).clamp_min(1)
RP = torch.randn(768, 3072, generator=torch.Generator().manual_seed(3)) / 768 ** .5
def feats(name, A_, X_, S_):
    if name == 'R': return torch.cat([A_ * S_, S_.float()], 1)
    return torch.relu(X_ @ RP)
perm = torch.randperm(N); tr = perm[:50000]; W = {}
for nm in ('R', 'P'):
    F = feats(nm, A[tr], X[tr], strong[tr]).cuda(); mu, sd = F.mean(0), F.std(0) + 1e-6; F = (F - mu) / sd
    Y = (A[tr] * ~strong[tr]).cuda(); ym = Y.mean(0)
    Wt = torch.linalg.solve(F.T @ F + 1e3 * torch.eye(F.shape[1], device='cuda'), F.T @ (Y - ym)); W[nm] = (Wt, mu, sd, ym); del F, Y; torch.cuda.empty_cache(); print('fit', nm, flush=True)

# S+P: ridge from input code to residual (a - sign mean) in weak band
F = torch.relu(X[tr] @ RP).cuda(); mu, sd = F.mean(0), F.std(0) + 1e-6; F = (F - mu) / sd
smean = torch.where(A[tr] >= 0, mpos, mneg); Y = ((A[tr] - smean) * ~strong[tr]).cuda(); ym = Y.mean(0)
W['SP'] = (torch.linalg.solve(F.T @ F + 1e3 * torch.eye(3072, device='cuda'), F.T @ (Y - ym)), mu, sd, ym); del F, Y; torch.cuda.empty_cache()
ev = seqs[350:400]; h1.remove(); h2.remove()
def replace(mode, a, x):
    s_ = a.abs() >= p90.cuda(); sm = torch.where(a >= 0, mpos.cuda(), mneg.cuda())
    if mode == 'T': return a
    if mode == 'Z': return a * s_
    if mode == 'S': return torch.where(s_, a, sm)
    Wt, mu, sd, ym = W[mode]
    Fx = torch.cat([a * s_, s_.float()], 1) if mode == 'R' else torch.relu(x @ RP.cuda())
    pred = ((Fx - mu) / sd) @ Wt + ym
    if mode == 'SP': pred = sm + pred
    return torch.where(s_, a, pred)
# gradient of CE wrt MLP hidden activation, and per-method errors
cap2 = {}
def hk(mod, a):
    x = a[0].detach().clone().requires_grad_(True); cap2['a'] = x; return (x,) + tuple(a[1:])
hx = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap2.__setitem__('x', o.detach()))
hh = mlp.c_proj.register_forward_pre_hook(hk)
G, AA, XX = [], [], []
for b in range(0, 50, 5):
    x = ev[b:b + 5].cuda(); lg = m(x).logits.float()[:, 8:-1]
    loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='sum')
    g, = torch.autograd.grad(loss, cap2['a'])
    G.append(g[:, 8:].reshape(-1, 3072).float().detach()); AA.append(cap2['a'][:, 8:].reshape(-1, 3072).float().detach()); XX.append(cap2['x'][:, 8:].reshape(-1, 768).float())
hh.remove(); hx.remove(); G = torch.cat(G); Ae = torch.cat(AA); Xe = torch.cat(XX)
weak = Ae.abs() < p90.cuda()
Wk = (Ae * weak); Wk = Wk - Wk.mean(0); U, Sv, Vh = torch.linalg.svd(Wk[:6000], full_matrices=False); V50 = Vh[:50].T
gw = G * weak; g_in = ((gw @ V50) ** 2).sum() / (gw ** 2).sum()
res = dict(grad_energy_in_top50=float(g_in), random_expect=50 / 3072)
with torch.no_grad():
    for mode in ('S', 'P', 'R', 'SP', 'Z'):
        e = (replace(mode, Ae, Xe) - Ae) * weak
        res[mode] = dict(err_energy=float((e ** 2).sum(1).mean()), grad_dot=float((G * e).sum(1).mean()), grad_absdot=float((G * e).sum(1).abs().mean()),
                         err_in_top50=float(((e @ V50) ** 2).sum() / (e ** 2).sum()))
        print(mode, res[mode], flush=True)
def run(mode):
    def hk2(mod, a):
        x = a[0]; v = x[:, 8:]; sh = v.shape; xx = cap['x'][:, 8:].reshape(-1, 768).float()
        x = x.clone(); x[:, 8:] = replace(mode, v.reshape(-1, 3072).float(), xx).reshape(sh).to(x.dtype); return (x,) + tuple(a[1:])
    hx2 = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach())); hh2 = mlp.c_proj.register_forward_pre_hook(hk2) if mode != 'T' else None; Ls = []
    with torch.no_grad():
        for b in range(0, 50, 10):
            x = ev[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    hx2.remove(); hh2 and hh2.remove(); return float(np.mean(Ls))
ce = {k: run(k) for k in ('T', 'S', 'P', 'R', 'SP', 'Z')}; res['dCE'] = {k: ce[k] - ce['T'] for k in ce}
from scipy.stats import spearmanr
ms = ['S', 'P', 'R', 'SP', 'Z']; dce = [res['dCE'][k] for k in ms]
res['rank_corr_absdot_vs_dCE'] = float(spearmanr([res[k]['grad_absdot'] for k in ms], dce)[0]); res['rank_corr_energy_vs_dCE'] = float(spearmanr([res[k]['err_energy'] for k in ms], dce)[0])
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w18_gpt2_L{L}.json'), 'w'), indent=1)
