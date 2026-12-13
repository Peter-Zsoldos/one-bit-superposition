import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); V = len(tok)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 11][:40]
seqs = torch.tensor([tok(d)['input_ids'][j * 128:(j + 1) * 128 + 1] for d in docs for j in range(4)])   # 129 tokens: last one = next token of position 127
did = torch.arange(40).repeat_interleave(4); tr_s = torch.tensor([j % 4 != 3 for j in range(160)])
T0 = 8; cur_t = seqs[:, T0:128]; nxt_t = seqs[:, T0 + 1:129]; prv_t = seqs[:, T0 - 1:127]; pos = torch.arange(T0, 128).expand(160, -1); art = did[:, None].expand(160, 128 - T0)
res = {}
def table_r2(key, nkeys, z, q, k_shr=5.):
    trm = tr_s[:, None, None] & q; tem = (~tr_s)[:, None, None] & q
    sums = torch.zeros(nkeys, z.shape[-1]); cnt = torch.zeros(nkeys, z.shape[-1])
    zf = torch.where(trm, z, torch.zeros_like(z)).reshape(-1, z.shape[-1]); cf = trm.float().reshape(-1, z.shape[-1]); kf = key.reshape(-1)
    sums.index_add_(0, kf, zf); cnt.index_add_(0, kf, cf)
    mu = (zf.sum(0) / cf.sum(0).clamp(min=1)); pred = (sums + k_shr * mu) / (cnt + k_shr)
    p = pred[key.reshape(-1)].reshape(z.shape); e = torch.where(tem, z - p, torch.zeros_like(z)).pow(2).sum((0, 1)); d = torch.where(tem, z - mu, torch.zeros_like(z)).pow(2).sum((0, 1))
    return (1 - e / d.clamp(min=1e-9))
for L in (2, 6, 10):
    blk = m.transformer.h[L]; S = {}
    h1 = blk.mlp.c_fc.register_forward_hook(lambda mod, a, o: S.__setitem__('z', o)); h2 = blk.mlp.c_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0])); h3 = blk.mlp.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
    Z, Hh, X = [], [], []
    for b in range(0, 160, 20): m(seqs[b:b + 20, :128]); Z.append(S['z'][:, T0:]); Hh.append(S['h'][:, T0:]); X.append(S['x'][:, T0:])
    h1.remove(); h2.remove(); h3.remove(); Z, Hh, X = torch.cat(Z), torch.cat(Hh), torch.cat(X)
    p90 = torch.quantile(Hh.reshape(-1, 3072)[torch.randperm(Hh.shape[0] * Hh.shape[1])[:20000]].abs(), .9, 0)
    nid = torch.randperm(3072)[:400]; z = Z[..., nid]; q = (Hh[..., nid].abs() < p90[nid])
    r = {}
    for name, key, nk in (('current_token', cur_t, V), ('next_token', nxt_t, V), ('previous_token', prv_t, V), ('position', pos, 128), ('article', art, 40)):
        r[f'R2_{name}'] = float(table_r2(key, nk, z, q).median())
    # linear in top-k PCs of x (fit on train tokens)
    Xf = X.reshape(-1, 768); trt = tr_s[:, None].expand(160, 128 - T0).reshape(-1); mu = Xf[trt].mean(0)
    U = torch.linalg.eigh(torch.cov((Xf[trt] - mu).T))[1].flip(1)
    zf, qf = z.reshape(-1, 400), q.reshape(-1, 400)
    for k in (8, 64, 768):
        Pk = torch.cat([(Xf - mu) @ U[:, :k], torch.ones(Xf.shape[0], 1)], 1); r2s = []
        for j in range(400):
            a_ = trt & qf[:, j]; b_ = (~trt) & qf[:, j]
            if b_.sum() < 50: continue
            w = torch.linalg.lstsq(Pk[a_], zf[a_, j:j + 1]).solution; p = Pk[b_] @ w
            r2s.append(float(1 - (p[:, 0] - zf[b_, j]).pow(2).sum() / (zf[b_, j] - zf[b_, j].mean()).pow(2).sum()))
        r[f'R2_top{k}_PCs'] = float(np.median(r2s))
    res[f'L{L}'] = r; print('L', L, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(H, 'z1_gpt2.json'), 'w'), indent=1)
