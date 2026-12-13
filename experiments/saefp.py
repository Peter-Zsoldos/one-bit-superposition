import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 10][:40]
seqs = torch.tensor([tok(d)['input_ids'][j * 128:(j + 1) * 128] for d in docs for j in range(4)]).cuda(); did = torch.arange(40).repeat_interleave(4)
tr = torch.tensor([j % 4 != 3 for j in range(160)]); TOK = seqs[:, 8:].cpu()
def docid(C):
    C = C.float(); C = C - C[tr].reshape(-1, C.shape[-1]).mean(0)
    W = C.reshape(160, 4, 30, -1).mean(2)                      # 4 windows of 30 tokens per chunk
    cent = torch.stack([W[(did == d) & tr].reshape(-1, W.shape[-1]).mean(0) for d in range(40)]); cent = cent / cent.norm(dim=1, keepdim=True).clamp_min(1e-9)
    Wt = W[~tr]; Wt = Wt / Wt.norm(dim=-1, keepdim=True).clamp_min(1e-9); pred = (Wt @ cent.T).argmax(-1)
    return float((pred == did[~tr][:, None]).float().mean())
res = {}
for L in (2, 6, 10):
    blk = m.transformer.h[L]; S = {}
    hk = blk.ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
    Xs = []
    for b in range(0, 160, 20): m(seqs[b:b + 20]); Xs.append(S['x'][:, 8:].float())
    hk.remove(); X = torch.cat(Xs)
    sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cuda'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    Xf = X.reshape(-1, 768); Zs, Xrs = [], []
    for i in range(0, Xf.shape[0], 4096): z = sae.encode(Xf[i:i + 4096]); Zs.append(z); Xrs.append(sae.decode(z))
    Z, Xr = torch.cat(Zs), torch.cat(Xrs); del Zs, Xrs
    mlp = lambda x: blk.mlp.act(blk.mlp.c_fc(blk.ln_2(x)))
    Ht = torch.cat([mlp(Xf[i:i + 4096]) for i in range(0, Xf.shape[0], 4096)]); Hr = torch.cat([mlp(Xr[i:i + 4096]) for i in range(0, Xr.shape[0], 4096)])
    p90 = Ht[torch.randperm(Ht.shape[0])[:20000]].abs().quantile(.9, 0); q = Ht.abs() < p90
    qb_t = torch.where(q, torch.sign(Ht), torch.zeros_like(Ht)); qb_r = torch.where(q, torch.sign(Hr), torch.zeros_like(Hr))
    sh = lambda A: A.reshape(160, 120, -1).cpu()
    r = dict(quiet_true=docid(sh(qb_t)), quiet_from_sae=docid(sh(qb_r)), sae_latents=docid(sh(Z)), sae_error=docid(sh(Xf - Xr)), residual=docid(sh(Xf)), sae_recon=docid(sh(Xr)))
    # per-neuron context dependence vs flip rate
    tokf = TOK.reshape(-1).cuda(); bits = (Ht > 0).float(); uniq, inv, cnt = torch.unique(tokf, return_inverse=True, return_counts=True); ok = cnt[inv] >= 5
    sums = torch.zeros(len(uniq), 3072, device='cuda').index_add_(0, inv, bits); mean_tok = (sums / cnt[:, None])[inv]
    qm = q & ok[:, None]; v_tot = ((bits - (bits * qm).sum(0) / qm.sum(0)) ** 2 * qm).sum(0); v_res = ((bits - mean_tok) ** 2 * qm).sum(0)
    ctx = (v_res / v_tot.clamp_min(1e-9)).cpu().numpy(); flip = ((((Ht > 0) != (Hr > 0)) & q).sum(0) / q.sum(0).clamp_min(1)).float().cpu().numpy(); good = (q.sum(0) > 500).cpu().numpy()
    r['spearman_ctx_flip'] = float(spearmanr(ctx[good], flip[good])[0]); qs = np.quantile(ctx[good], [.25, .75])
    r['flip_low_ctx'] = float(flip[good][ctx[good] <= qs[0]].mean()); r['flip_high_ctx'] = float(flip[good][ctx[good] >= qs[1]].mean())
    res[L] = r; print('L', L, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True); del sae, Z, Ht, Hr; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(H, 'saefp_gpt2.json'), 'w'), indent=1)
