import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); L = 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = tok(RAW)['input_ids']; seqs = torch.tensor(ids[:200 * 128]).view(200, 128)
S = {}; hk = m.transformer.h[L].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
def acts(sq): return torch.cat([(m(sq[b:b + 20]), S['x'][:, 16:].float())[1] for b in range(0, sq.shape[0], 20)]).reshape(-1, 768)
X0 = acts(seqs); res = {}; g = torch.Generator().manual_seed(1)
def noisy(p):   # replace other tokens with random ones; the evaluated position keeps its own token because we compare every position, so do it per-position-free: corrupt all, then restore the token itself at each position is impossible in one pass -> corrupt tokens at positions < t only, by corrupting a random mask and keeping a fixed set of evaluated positions clean
    sq = seqs.clone(); msk = torch.rand(sq.shape, generator=g) < p; msk[:, 16:] &= (torch.arange(128)[16:] % 2 == 0)   # odd positions are never corrupted
    sq[msk] = torch.randint(0, 50257, (int(msk.sum()),), generator=g); return sq
EVAL = (torch.arange(16, 128) % 2 == 1)          # evaluated positions: odd ones (kept clean themselves)
def ev(Xa): return Xa.reshape(200, 112, 768)[:, EVAL].reshape(-1, 768)
Xc = ev(X0); mu = Xc.mean(0); Sg = torch.cov((Xc - mu).T.double())
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
Wd = sae.W_dec.detach().float(); Wd = Wd / Wd.norm(dim=1, keepdim=True)
def geig(Ss, Nn, k=32):
    Nn = Nn + 1e-4 * torch.trace(Nn) / Nn.shape[0] * torch.eye(Nn.shape[0], dtype=Nn.dtype)
    Lc = torch.linalg.cholesky(Nn); Li = torch.linalg.inv(Lc); M = Li @ Ss @ Li.T; ev_, U = torch.linalg.eigh(M); V = (Li.T @ U[:, -k:]).flip(1).float()
    return V / V.norm(dim=0, keepdim=True), ev_.flip(0)[:k].float()
def match(V): return float((Wd @ V).abs().max(0).values.mean())
def purity(V, Xa, toks):
    P = (Xa - Xa.mean(0)) @ V; out = []
    for j in range(V.shape[1]):
        for sgn in (1, -1):
            top = torch.topk(sgn * P[:, j], 100).indices; out.append(float(torch.bincount(toks[top]).max()) / 100)
    return float(np.mean(out))
def overlap(A, B): return float((A.T @ B).abs().max(1).values.mean())
toks = seqs[:, 16:][:, EVAL].reshape(-1)
pcaV = torch.linalg.eigh(Sg)[1][:, -32:].flip(1).float(); R = torch.linalg.qr(torch.randn(768, 32, generator=g))[0]
res['pca'] = dict(sae_match=match(pcaV), purity=purity(pcaV, Xc, toks)); res['random'] = dict(sae_match=match(R), purity=purity(R, Xc, toks))
half = torch.arange(Xc.shape[0]) < Xc.shape[0] // 2; VS = {}
Zc = torch.cat([sae.encode(Xc[i:i + 2048]) for i in range(0, Xc.shape[0], 2048)]); alive = (Zc > 0).float().mean(0) > 0.002
for p in (.1, .3, .5):
    Xn = ev(acts(noisy(p))); D = (Xn - Xc).double(); Nn = torch.cov(D.T)
    V, lam = geig(Sg, Nn); VS[p] = V
    Va, _ = geig(torch.cov((Xc[half] - Xc[half].mean(0)).T.double()), torch.cov(D[half].T)); Vb, _ = geig(torch.cov((Xc[~half] - Xc[~half].mean(0)).T.double()), torch.cov(D[~half].T))
    Zn = torch.cat([sae.encode(Xn[i:i + 2048]) for i in range(0, Xn.shape[0], 2048)])
    zc, zn = Zc[:, alive], Zn[:, alive]; zc_, zn_ = zc - zc.mean(0), zn - zn.mean(0)
    surv = (zc_ * zn_).sum(0) / (zc_.norm(dim=0) * zn_.norm(dim=0)).clamp_min(1e-9)
    fpur = torch.tensor([float(torch.bincount(toks[torch.topk(zc[:, j], 50).indices]).max()) / 50 for j in range(zc.shape[1])])
    hi = fpur >= np.quantile(fpur.numpy(), .75); lo = fpur <= np.quantile(fpur.numpy(), .25)
    res[f'stable_p{p}'] = dict(sae_match=match(V), purity=purity(V, Xc, toks), top_snr=lam[:5].tolist(), split_half_overlap=overlap(Va, Vb),
                               feat_survival_median=float(surv.median()), surv_token_features=float(surv[hi].median()), surv_context_features=float(surv[lo].median()),
                               rho_purity_survival=float(np.corrcoef(fpur.numpy(), surv.numpy())[0, 1]))
    print(p, json.dumps(res[f'stable_p{p}']), flush=True)
res['noise_independence_p.1_vs_p.5'] = overlap(VS[.1], VS[.5]); res['pca_vs_stable_p.3'] = overlap(pcaV, VS[.3])
print(json.dumps({k: v for k, v in res.items() if not k.startswith('stable')}), flush=True); json.dump(res, open(os.path.join(H, 'ns1_gpt2.json'), 'w'), indent=1)
