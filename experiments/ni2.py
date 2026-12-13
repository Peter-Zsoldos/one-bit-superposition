import os, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); L = 6; S = {}
m.transformer.h[L].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0])); m.transformer.h[L].mlp.act.register_forward_hook(lambda mod, a, o: S.__setitem__('h', o))
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:400 * 128]).view(400, 128)
Zs, Hs = [], []
for b in range(0, 400, 20):
    m(seqs[b:b + 20]); x = S['x'][:, 8:].reshape(-1, 768); z = sae.encode(x); Zs.append(z.to_sparse()); Hs.append(S['h'][:, 8:].reshape(-1, 3072).clone())
Hh = torch.cat(Hs); freq = sum((z.to_dense() > 0).sum(0) for z in Zs); top = freq.argsort(descending=True)[:4096]
Z = torch.cat([z.to_dense()[:, top] for z in Zs]); del Zs; print('data', Z.shape, Hh.shape, flush=True)
n = Z.shape[0]; per = 120; seq_id = torch.arange(n) // per; te = seq_id >= 300; tr = ~te
mu, sd = Z[tr].mean(0), Z[tr].std(0).clamp_min(1e-6); Zn = (Z - mu) / sd
p90 = Hh[tr].abs().quantile(.9, 0) if Hh[tr].numel() < 16_000_000 else Hh[tr].abs().sort(0).values[int(.9 * (tr.sum() - 1))]
from sklearn.metrics import roc_auc_score
S['pre'] = None
rng = np.random.RandomState(0); NEU = rng.choice(3072, 300, replace=False); KS = [1, 2, 3, 5, 8, 16]; res = {}
p90s = Hh[tr].sort(0).values[int(.9 * (int(tr.sum()) - 1))]
def omp_auc(y, msk):
    idx_tr = (tr & msk).nonzero()[:, 0]; idx_te = (te & msk).nonzero()[:, 0]; yt = y[idx_tr].float(); ye = y[idx_te]
    if ye.float().mean() in (0., 1.) or len(idx_te) < 50: return None
    Zt, Ze = Zn[idx_tr], Zn[idx_te]; ym = yt.mean(); r = yt - ym; sel = []; out = []
    for k in range(1, 17):
        c = (Zt.T @ r).abs(); c[sel] = -1; sel.append(int(c.argmax()))
        A = Zt[:, sel]; w = torch.linalg.lstsq(A, (yt - ym)[:, None]).solution; r = (yt - ym) - (A @ w)[:, 0]
        if k in KS: out.append(roc_auc_score(ye.numpy(), (Ze[:, sel] @ w)[:, 0].numpy()))
    return out
allm = torch.ones(n, dtype=torch.bool)
for kind in ('loud_fire', 'quiet_sign'):
    R = []
    for nn_ in NEU:
        h = Hh[:, nn_]
        if kind == 'loud_fire': o = omp_auc(h >= p90s[nn_], allm)
        else: o = omp_auc(h > 0, h.abs() < p90[nn_])
        if o is not None: R.append(o)
    R = np.array(R); res[kind] = dict(n=len(R), median_auc_by_k=dict(zip(KS, np.median(R, 0).tolist())))
    print(kind, len(R), {k: round(float(v), 3) for k, v in zip(KS, np.median(R, 0))}, flush=True)
json.dump(res, open(os.path.join(H, 'ni2_gpt2_L6.json'), 'w'), indent=1)
