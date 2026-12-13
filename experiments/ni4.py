import os, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); L = int(os.environ.get('NI_L', '6')); S = {}; blk = m.transformer.h[L]
blk.ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0])); blk.mlp.act.register_forward_hook(lambda mod, a, o: S.__setitem__('h', o))
blk.mlp.c_fc.register_forward_hook(lambda mod, a, o: S.__setitem__('pre', o))
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:300 * 128]).view(300, 128)
rng = np.random.RandomState(0); NEU = torch.tensor(rng.choice(3072, 300, replace=False))
W0 = blk.mlp.c_fc.weight[:, NEU]; RW = torch.randn(768, 300, generator=torch.Generator().manual_seed(1)); RW = RW / RW.norm(dim=0) * W0.norm(dim=0)
W = torch.cat([W0, RW], 1); NN = 600; gam = blk.ln_2.weight; D = sae.W_dec            # (768,300), (32k,768)
WD = (D * gam) @ W                                                                 # (32k, 300): latent j -> neuron n, before 1/sigma
Hs, Cs_idx, Cs_val, PRE, REC = [], [], [], [], []
for b in range(0, 300, 10):
    m(seqs[b:b + 10]); x = S['x'][:, 8:].reshape(-1, 768); pre0 = S['pre'][:, 8:].reshape(-1, 3072)[:, NEU]; xl = blk.ln_2(S['x'][:, 8:]).reshape(-1, 768); pre_r = xl @ RW; pre = torch.cat([pre0, pre_r], 1); h = pre
    sig = (x.var(-1, unbiased=False) + blk.ln_2.eps).sqrt()[:, None]; z = sae.encode(x)
    Hs.append(h); PRE.append(pre)
    nz = z.abs() > 0; k = int(nz.sum(1).max()); tv, ti = z.topk(k, -1)                       # active latents per token
    contrib = tv[:, :, None] * WD[ti] / sig[:, :, None]
    Cs_idx.append(ti); Cs_val.append(contrib.half()); REC.append(contrib.sum(1))
H_ = torch.cat(Hs); P_ = torch.cat(PRE); R_ = torch.cat(REC); print('tokens', H_.shape[0], flush=True)
p90 = H_.sort(0).values[int(.9 * (H_.shape[0] - 1))]; qthr = H_.abs().sort(0).values[int(.9 * (H_.shape[0] - 1))]
per_tok = list(zip(Cs_idx, Cs_val))
from sklearn.cluster import KMeans
Dn = torch.nn.functional.normalize(D, dim=1).numpy()
GR = {g: torch.tensor(KMeans(g, n_init=1, random_state=0).fit(Dn).labels_) for g in (64, 256, 1024)}; print('clustered', flush=True)
res = {}
for n in range(NN):
    loud = (H_[:, n] >= p90[n]).nonzero()[:, 0]; tops = []; row = 0
    for ti, cv in per_tok:
        T = ti.shape[0]; lo = loud[(loud >= row) & (loud < row + T)] - row
        if len(lo): c = cv[lo, :, n].float(); tops.append(ti[lo, c.argmax(1)])
        row += T
    tops = torch.cat(tops)
    for g in (None, 64, 256, 1024):
        lab = tops if g is None else GR[g][tops]; u, cnt = torch.unique(lab, return_counts=True); cnt = cnt.sort(descending=True).values.float()
        key = ('real' if n < 300 else 'random') + f'_{g or "latent"}'; res.setdefault(key, {'cons': [], 'cover80': []})
        res[key]['cons'].append(float(cnt[0] / cnt.sum())); res[key]['cover80'].append(int((torch.cumsum(cnt, 0) / cnt.sum() < .8).sum() + 1))
out = {k: dict(cons_median=float(np.median(v['cons'])), cons_q75=float(np.percentile(v['cons'], 75)), cover80_median=float(np.median(v['cover80']))) for k, v in res.items()}
for k, v in out.items(): print(k, {a: round(b, 3) for a, b in v.items()}, flush=True)
json.dump(out, open(os.path.join(H, f'ni4_gpt2_L{L}.json'), 'w'), indent=1)
