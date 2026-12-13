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
rng = np.random.RandomState(0); NEU = rng.choice(3072, 300, replace=False); KS = list(range(1, 17)); res = {}
def omp(y):
    yt, ye = y[tr], y[te]; ym = yt.mean(); r = yt - ym; sel = []; out = []
    Zt, Ze = Zn[tr], Zn[te]
    for k in KS:
        c = (Zt.T @ r).abs(); c[sel] = -1; sel.append(int(c.argmax()))
        A = Zt[:, sel]; w = torch.linalg.lstsq(A, (yt - ym)[:, None]).solution; r = (yt - ym) - (A @ w)[:, 0]
        pe = (Ze[:, sel] @ w)[:, 0] + ym; out.append(float(1 - ((ye - pe) ** 2).sum() / ((ye - ye.mean()) ** 2).sum()))
    return out
for kind in ('loud', 'quiet', 'full'):
    R = []
    for nn_ in NEU:
        h = Hh[:, nn_]; q = h.abs() < p90[nn_]
        y = h * (~q) if kind == 'loud' else (h * q if kind == 'quiet' else h)
        R.append(omp(y))
    R = np.array(R); res[kind] = dict(median_R2_by_k=np.median(R, 0).tolist(), mean_R2_by_k=R.mean(0).tolist())
    print(kind, 'median R2 k=1,3,8,16:', [round(float(np.median(R[:, k - 1])), 3) for k in (1, 3, 8, 16)], flush=True)
json.dump(res, open(os.path.join(H, 'ni1_gpt2_L6.json'), 'w'), indent=1)
