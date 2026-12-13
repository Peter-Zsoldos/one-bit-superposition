import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 10][:40]
seqs = torch.tensor([tok(d)['input_ids'][j * 128:(j + 1) * 128] for d in docs for j in range(4)]); did = torch.arange(40).repeat_interleave(4)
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
    sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    Xf = X.reshape(-1, 768); Xr = torch.cat([sae.decode(sae.encode(Xf[i:i + 2048])) for i in range(0, Xf.shape[0], 2048)])
    E = Xf - Xr; mu = Xf.mean(0); Xc = Xf - mu; fvu = float((E - E.mean(0)).pow(2).sum() / Xc.pow(2).sum())
    U, Sv, Vt = torch.linalg.svd(Xc[::4], full_matrices=False); ev = Sv ** 2 / (Sv ** 2).sum(); cum = torch.cumsum(ev, 0)
    k = int((cum < 1 - fvu).sum()) + 1; P = Vt[:k]; Epca = Xc - (Xc @ P.T) @ P
    sh = lambda A: A.reshape(160, 120, -1)
    r = dict(fvu_sae=fvu, pca_k=k, residual=docid(sh(Xf)), sae_error=docid(sh(E)), pca_error=docid(sh(Epca)))
    g = torch.Generator().manual_seed(L)
    for kk in (8, 32, 128):
        R = torch.linalg.qr(torch.randn(768, kk, generator=g))[0]
        r[f'resid_rand{kk}'] = docid(sh(Xf @ R)); r[f'err_rand{kk}'] = docid(sh(E @ R))
    res[L] = r; print('L', L, json.dumps({kk: round(v, 3) for kk, v in r.items()}), flush=True); del sae
json.dump(res, open(os.path.join(H, 'saefp_ctl_gpt2.json'), 'w'), indent=1)
