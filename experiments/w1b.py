# W1b: decompose each neuron's pre-activation into SAE-latent contributions, by activation band (GPT-2 small, MLP layer 6, OAI resid-mid 32k SAE)
import os, sys, json, time, glob, numpy as np, torch, warnings, pandas as pd
warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); R = np.random.default_rng(0)
NSEQ, T, NNEU, NPOS, L = 3000, 128, 150, 100, 6
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2', dtype=torch.float32).cuda().eval()
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
text = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:200000] if t.strip())
ids = tok(text[:9_000_000])['input_ids']; seqs = torch.tensor(ids[: NSEQ * T]).view(NSEQ, T)
blk = m.transformer.h[L]; width = blk.mlp.c_fc.weight.shape[1]
cand = R.choice(width, NNEU * 2, replace=False); NI = sorted(int(n) for n in cand[:NNEU]); col = {n: i for i, n in enumerate(NI)}
cap = {}
h1 = blk.ln_2.register_forward_pre_hook(lambda mod, a: cap.__setitem__('x', a[0].detach()))
h2 = blk.mlp.c_fc.register_forward_hook(lambda mod, a, o: cap.__setitem__('pre', o.detach()))
ACT = []
with torch.no_grad():
    for b in range(0, NSEQ, 32):
        m(seqs[b:b + 32].cuda()); ACT.append(torch.nn.functional.gelu(cap['pre'][..., NI], approximate='tanh').cpu().half())
ACT = torch.cat(ACT).float().numpy(); ACT[:, :8] = -np.inf
print('acts', ACT.shape, flush=True)
BANDS = {'TOP': (99.9, 100), 'STRONG': (99, 99.9), 'MID': (90, 99), 'WEAK': (50, 90)}
want = {}   # (seq) -> list of (p, neuron, band)
plan = {}
for n in NI:
    a = ACT[:, :, col[n]]; v = a[a > 0]
    if len(v) < 2000: continue
    plan[n] = {}
    for b, (lo, hi) in BANDS.items():
        qlo, qhi = np.percentile(v, lo), (np.percentile(v, hi) if hi < 100 else np.inf)
        idx = np.argwhere((a >= qlo) & (a < qhi)); idx = idx[R.permutation(len(idx))][: NPOS * (2 if b == 'TOP' else 1)]
        plan[n][b] = [tuple(map(int, x)) for x in idx]
        for s, p in plan[n][b]: want.setdefault(s, []).append(p)
X = {}
with torch.no_grad():
    for s in sorted(want):
        m(seqs[s:s + 1].cuda())
        for p in set(want[s]): X[(s, p)] = (cap['x'][0, p].clone(), cap['pre'][0, p, NI].clone())
h1.remove(); h2.remove()
gamma, beta = blk.ln_2.weight.detach(), blk.ln_2.bias.detach(); Win, bin_ = blk.mlp.c_fc.weight.detach(), blk.mlp.c_fc.bias.detach()   # Win: 768 x 3072
D = sae.W_dec.detach().float(); Dn = D / D.norm(dim=1, keepdim=True)
def contrib(xs, n):
    # pre_n = (gamma*w_n) . LN0(x) + beta.w_n + b_n ; LN0(x) ~= sum_j z_j d_j + b_dec  (SAE in normalised space)
    x = torch.stack(xs); z = sae.encode(x)   # sae applies its own layer norm internally
    g = (gamma * Win[:, n]) ; G = D @ g     # 32768
    c = z * G[None]; return c, z
out = {}; t0 = time.time()
for q, n in enumerate(plan):
    top = plan[n]['TOP']; tdef, teval = top[: len(top) // 2], top[len(top) // 2:]
    if len(teval) < 20: continue
    cdef, _ = contrib([X[k][0] for k in tdef], n); own = torch.topk(cdef.clamp_min(0).mean(0), 10).indices
    rel_mask = ((Dn @ Dn[own].T).max(1).values > 0.3); rel_mask[own] = False
    r = {}
    for b in BANDS:
        pos = teval if b == 'TOP' else plan[n][b]
        if len(pos) < 20: break
        c, z = contrib([X[k][0] for k in pos], n); cp = c.clamp_min(0); tot = cp.sum(1) + 1e-9
        pre = torch.stack([X[k][1][col[n]] for k in pos])
        share_own = (cp[:, own].sum(1) / tot); share_rel = (cp[:, rel_mask].sum(1) / tot)
        oth = cp.clone(); oth[:, own] = 0; oth[:, rel_mask] = 0
        share_oth = oth.sum(1) / tot; PR = tot ** 2 / (cp ** 2).sum(1).clamp_min(1e-12)
        topo = oth.argmax(1); vals, cnt = torch.unique(topo, return_counts=True); conc = float(cnt.sort(descending=True).values[:5].sum() / len(pos))
        top5oth = (oth.topk(5, dim=1).values.sum(1) / tot)
        r[b] = dict(share_own=float(share_own.median()), share_rel=float(share_rel.median()), share_other=float(share_oth.median()),
                    share_top5_other=float(top5oth.median()), PR=float(PR.median()), recur_conc=float(conc), n_active=float((z > 0).sum(1).float().median()),
                    pos_contrib_total=float(tot.median()), pre=float(pre.median()))
    if len(r) == 4: out[n] = r
    if len(out) % 25 == 0: print(len(out), 'neurons %.0fs' % (time.time() - t0), flush=True)
def med(b, k): return float(np.median([v[b][k] for v in out.values()]))
summ = {b: {k: round(med(b, k), 4) for k in out[next(iter(out))][b]} for b in BANDS}
print(json.dumps(summ, indent=0)); json.dump(dict(per_neuron=out, summary=summ), open(os.path.join(H, 'w1b_gpt2.json'), 'w'))
