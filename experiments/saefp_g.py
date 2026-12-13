import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('google/gemma-2-2b'); m = AutoModelForCausalLM.from_pretrained('google/gemma-2-2b', torch_dtype=torch.bfloat16).cuda().eval()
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
for L in (6, 12, 18):
    blk = m.model.layers[L]; S = {}; SPL = {'on': False, 'xr': None, 'b': 0}
    sae = SAE.from_pretrained('gemma-scope-2b-pt-res-canonical', f'layer_{L - 1}/width_16k/canonical', device='cuda'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    def pre(mod, args, kwargs):
        x = args[0] if args else kwargs['hidden_states']; S['x'] = x[:, 8:].float()
        if not SPL['on']: return None
        z = sae.encode(x.reshape(-1, x.shape[-1]).to(sae.W_enc.dtype)); xr = sae.decode(z).reshape(x.shape).to(x.dtype); S['z'] = z.reshape(x.shape[0], x.shape[1], -1)[:, 8:].float(); S['xr'] = xr[:, 8:].float()
        if args: return (xr,) + tuple(args[1:]), kwargs
        kwargs['hidden_states'] = xr; return args, kwargs
    h1 = blk.register_forward_pre_hook(pre, with_kwargs=True); h2 = blk.mlp.down_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:].float()))
    Xs, Hts, Hrs, Zs, Xrs = [], [], [], [], []
    for b in range(0, 160, 10):
        SPL['on'] = False; m(seqs[b:b + 10]); Xs.append(S['x']); Hts.append(S['h'])
        SPL['on'] = True; m(seqs[b:b + 10]); Hrs.append(S['h']); Zs.append(S['z'].half()); Xrs.append(S['xr'])
    h1.remove(); h2.remove()
    Xf = torch.cat(Xs).reshape(-1, Xs[0].shape[-1]); Xr = torch.cat(Xrs).reshape(-1, Xf.shape[-1]); Z = torch.cat(Zs).reshape(-1, Zs[0].shape[-1]).float()
    Ht = torch.cat(Hts).reshape(-1, Hts[0].shape[-1]); Hr = torch.cat(Hrs).reshape(-1, Ht.shape[-1]); del Xs, Hts, Hrs, Zs, Xrs
    p90 = Ht[torch.randperm(Ht.shape[0])[:20000]].abs().quantile(.9, 0); q = Ht.abs() < p90
    qb_t = torch.where(q, torch.sign(Ht), torch.zeros_like(Ht)); qb_r = torch.where(q, torch.sign(Hr), torch.zeros_like(Hr))
    sh = lambda A: A.reshape(160, 120, -1).cpu()
    r = dict(quiet_true=docid(sh(qb_t)), quiet_from_sae=docid(sh(qb_r)), sae_latents=docid(sh(Z)), sae_error=docid(sh(Xf - Xr)), residual=docid(sh(Xf)), sae_recon=docid(sh(Xr)))
    # per-neuron context dependence vs flip rate
    tokf = TOK.reshape(-1).cuda(); bits = (Ht > 0).float(); uniq, inv, cnt = torch.unique(tokf, return_inverse=True, return_counts=True); ok = cnt[inv] >= 5
    sums = torch.zeros(len(uniq), Ht.shape[1], device='cuda').index_add_(0, inv, bits); mean_tok = (sums / cnt[:, None])[inv]
    qm = q & ok[:, None]; v_tot = ((bits - (bits * qm).sum(0) / qm.sum(0)) ** 2 * qm).sum(0); v_res = ((bits - mean_tok) ** 2 * qm).sum(0)
    ctx = (v_res / v_tot.clamp_min(1e-9)).cpu().numpy(); flip = ((((Ht > 0) != (Hr > 0)) & q).sum(0) / q.sum(0).clamp_min(1)).float().cpu().numpy(); good = (q.sum(0) > 500).cpu().numpy()
    r['spearman_ctx_flip'] = float(spearmanr(ctx[good], flip[good])[0]); qs = np.quantile(ctx[good], [.25, .75])
    r['flip_low_ctx'] = float(flip[good][ctx[good] <= qs[0]].mean()); r['flip_high_ctx'] = float(flip[good][ctx[good] >= qs[1]].mean())
    res[L] = r; print('L', L, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True); del sae, Z, Ht, Hr; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(H, 'saefp_gemma.json'), 'w'), indent=1)
