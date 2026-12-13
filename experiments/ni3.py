import os, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); L = 6; S = {}; blk = m.transformer.h[L]
blk.ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0])); blk.mlp.act.register_forward_hook(lambda mod, a, o: S.__setitem__('h', o))
blk.mlp.c_fc.register_forward_hook(lambda mod, a, o: S.__setitem__('pre', o))
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:300 * 128]).view(300, 128)
rng = np.random.RandomState(0); NEU = torch.tensor(rng.choice(3072, 300, replace=False))
W = blk.mlp.c_fc.weight[:, NEU]; gam = blk.ln_2.weight; D = sae.W_dec            # (768,300), (32k,768)
WD = (D * gam) @ W                                                                 # (32k, 300): latent j -> neuron n, before 1/sigma
Hs, Cs_idx, Cs_val, PRE, REC = [], [], [], [], []
for b in range(0, 300, 10):
    m(seqs[b:b + 10]); x = S['x'][:, 8:].reshape(-1, 768); h = S['h'][:, 8:].reshape(-1, 3072)[:, NEU]; pre = S['pre'][:, 8:].reshape(-1, 3072)[:, NEU]
    sig = (x.var(-1, unbiased=False) + blk.ln_2.eps).sqrt()[:, None]; z = sae.encode(x)
    Hs.append(h); PRE.append(pre)
    nz = z.abs() > 0; k = int(nz.sum(1).max()); tv, ti = z.topk(k, -1)                       # active latents per token
    contrib = tv[:, :, None] * WD[ti] / sig[:, :, None]                                    # (T, k, 300)
    Cs_idx.append(ti); Cs_val.append(contrib.half()); REC.append(contrib.sum(1))
H_ = torch.cat(Hs); P_ = torch.cat(PRE); R_ = torch.cat(REC); print('tokens', H_.shape[0], flush=True)
p90 = H_.sort(0).values[int(.9 * (H_.shape[0] - 1))]; qthr = H_.abs().sort(0).values[int(.9 * (H_.shape[0] - 1))]
res = {'n_neurons': 300}; top1L, top3L, top1Q, top3Q, cons, ncov, errsh = [], [], [], [], [], [], []
off = 0; per_tok = []
for ti, cv in zip(Cs_idx, Cs_val): per_tok.append((ti, cv.float()))
allI = torch.cat([t for t, _ in per_tok]) if all(t.shape[1] == per_tok[0][0].shape[1] for t, _ in per_tok) else None
for n in range(300):
    loud = (H_[:, n] >= p90[n]).nonzero()[:, 0]; quiet = (H_[:, n].abs() < qthr[n]).nonzero()[:, 0]
    tl3, tl1, tq3, tq1, tops = [], [], [], [], []; row = 0
    for ti, cv in per_tok:
        T = ti.shape[0]; lo = loud[(loud >= row) & (loud < row + T)] - row; qu = quiet[(quiet >= row) & (quiet < row + T)] - row
        if len(lo):
            c = cv[lo, :, n]; pos = c.clamp_min(0); tot = pos.sum(1).clamp_min(1e-6); sv = pos.sort(1, descending=True).values
            tl1 += (sv[:, 0] / tot).tolist(); tl3 += (sv[:, :3].sum(1) / tot).tolist(); tops += ti[lo, c.argmax(1)].tolist()
        if len(qu):
            c = cv[qu, :, n].abs(); tot = c.sum(1).clamp_min(1e-6); sv = c.sort(1, descending=True).values
            tq1 += (sv[:, 0] / tot).tolist(); tq3 += (sv[:, :3].sum(1) / tot).tolist()
        row += T
    top1L.append(np.median(tl1)); top3L.append(np.median(tl3)); top1Q.append(np.median(tq1)); top3Q.append(np.median(tq3))
    u, cnt = np.unique(tops, return_counts=True); cnt = np.sort(cnt)[::-1]; cons.append(cnt[0] / cnt.sum()); ncov.append(int(np.searchsorted(np.cumsum(cnt) / cnt.sum(), .8) + 1))
    errsh.append(float(((P_[loud, n] - R_[loud, n]).abs() / (P_[loud, n].abs() + (P_[loud, n] - R_[loud, n]).abs()).clamp_min(1e-6)).median()))
for k_, v in dict(loud_top1=top1L, loud_top3=top3L, quiet_top1=top1Q, quiet_top3=top3Q, loud_top_latent_consistency=cons, loud_latents_cover80=ncov, loud_error_bias_share=errsh).items():
    res[k_] = dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75))); print(k_, {a: round(b, 3) for a, b in res[k_].items()}, flush=True)
json.dump(res, open(os.path.join(H, 'ni3_gpt2_L6.json'), 'w'), indent=1)
