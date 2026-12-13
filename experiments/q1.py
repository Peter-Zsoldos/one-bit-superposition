import os, sys, json, numpy as np, torch, glob, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; REV = sys.argv[2] if len(sys.argv) > 2 else None; torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, torch_dtype=torch.float32).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:20000] if t.strip())[:800000]; seqs = torch.tensor(tok(RAW)['input_ids'][:300 * 128]).view(300, 128)
blocks = m.transformer.h if hasattr(m, 'transformer') else m.gpt_neox.layers; nL = len(blocks); LS = [nL // 6, nL // 2, (5 * nL) // 6]
fcs = [blocks[L].mlp.c_fc if hasattr(blocks[L].mlp, 'c_fc') else blocks[L].mlp.dense_h_to_4h for L in LS]
outs = [blocks[L].mlp.c_proj if hasattr(blocks[L].mlp, 'c_proj') else blocks[L].mlp.dense_4h_to_h for L in LS]
S = {}
for i, (fc, oc) in enumerate(zip(fcs, outs)):
    fc.register_forward_pre_hook(lambda mod, a, i=i: S.__setitem__(('x', i), a[0].detach()))
    def zf(mod, a, o, i=i): o.retain_grad(); S[('z', i)] = o
    fc.register_forward_hook(zf)
    oc.register_forward_pre_hook(lambda mod, a, i=i: S.__setitem__(('h', i), a[0].detach()))
    def of(mod, a, o, i=i): o.retain_grad(); S[('o', i)] = o
    oc.register_forward_hook(of)
# thresholds from first 40 seqs
with torch.no_grad():
    Hc = [[] for _ in LS]
    for b in range(0, 40, 10):
        m(seqs[b:b + 10])
        for i in range(len(LS)): Hc[i].append(S[('h', i)][:, 8:].reshape(-1, S[('h', i)].shape[-1]))
    p90 = [torch.quantile(torch.cat(h).abs()[torch.randperm(torch.cat(h).shape[0])[:20000]], .9, 0) for h in Hc]
G = {k: [None, None] for k in [(i, w) for i in range(len(LS)) for w in ('in', 'out')]}
for b in range(100, 300, 20):
    m.zero_grad(); x = seqs[b:b + 20]; out = m(x, labels=x); out.loss.backward()
    for i in range(len(LS)):
        X, Z, Hh, O = S[('x', i)], S[('z', i)], S[('h', i)], S[('o', i)]
        dz, do = Z.grad.reshape(-1, Z.shape[-1]), O.grad.reshape(-1, O.shape[-1]); Xf, Hf = X.reshape(-1, X.shape[-1]), Hh.reshape(-1, Hh.shape[-1])
        q = (Hf.abs() < p90[i]).float()
        for j, mask in enumerate((q, 1 - q)):                     # 0 = quiet, 1 = loud
            gi = Xf.T @ (dz * mask)                               # d x dff : grad of input weights per neuron (column)
            go = (Hf * mask).T @ do                               # dff x d : grad of output weights per neuron (row)
            G[(i, 'in')][j] = gi if G[(i, 'in')][j] is None else G[(i, 'in')][j] + gi
            G[(i, 'out')][j] = go if G[(i, 'out')][j] is None else G[(i, 'out')][j] + go
res = {}
for i, L in enumerate(LS):
    r = {}
    for w, ax in (('in', 0), ('out', 1)):
        gq, gl = G[(i, w)]; nq, nl = gq.pow(2).sum(ax), gl.pow(2).sum(ax)
        share = nq / (nq + nl + 1e-30); cos = (gq * gl).sum(ax) / (nq.sqrt() * nl.sqrt() + 1e-30)
        r[f'{w}_quiet_share_median'] = float(share.median()); r[f'{w}_cos_median'] = float(cos.median())
    res[f'L{L}'] = r; print(NAME, REV, 'L', L, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(H, f"q1_{NAME.split('/')[-1]}{'_' + REV if REV else ''}.json"), 'w'), indent=1)
