# W1b-v2: band decomposition with (i) semantic relatedness of contributing SAE latents (via their own top contexts),
# (ii) own set = latents covering 80% of TOP contribution, (iii) random-direction null 'neurons'. GPT-2 small, MLP6, OAI resid-mid 32k.
import os, sys, json, time, glob, numpy as np, torch, warnings, pandas as pd
warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from sae_lens import SAE
from sentence_transformers import SentenceTransformer
H = os.path.dirname(os.path.abspath(__file__)); R = np.random.default_rng(0)
NSEQ, T, NNEU, NNULL, NPOS, L, WIN = 3000, 128, 100, 40, 100, 6, 32
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2', dtype=torch.float32).cuda().eval()
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
text = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:200000] if t.strip())
ids = tok(text[:9_000_000])['input_ids']; seqs = torch.tensor(ids[: NSEQ * T]).view(NSEQ, T)
blk = m.transformer.h[L]; width = blk.mlp.c_fc.weight.shape[1]
gamma = blk.ln_2.weight.detach(); Win = blk.mlp.c_fc.weight.detach(); D = sae.W_dec.detach().float(); nlat = D.shape[0]
cand = R.choice(width, NNEU * 3, replace=False); NI = sorted(int(n) for n in cand[:NNEU])
Wr = torch.randn(768, NNULL, device='cuda'); Wr = Wr / Wr.norm(dim=0, keepdim=True) * Win[:, NI].norm(dim=0).mean()   # null directions, matched norm
WALL = torch.cat([Win[:, NI], Wr], 1); names = [f'n{n}' for n in NI] + [f'rand{i}' for i in range(NNULL)]
G = D @ (gamma[:, None] * WALL)        # nlat x (NNEU+NNULL): contribution of latent j per unit activation
cap = {}
hk = blk.ln_2.register_forward_pre_hook(lambda mod, a: cap.__setitem__('x', a[0].detach()))
PRE, Z_lat, Z_val, Z_pos = [], [], [], []
with torch.no_grad():
    for b in range(0, NSEQ, 32):
        m(seqs[b:b + 32].cuda()); x = cap['x'].reshape(-1, 768); z = sae.encode(x)
        ln0 = (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        PRE.append((ln0 @ (gamma[:, None] * WALL)).cpu().half())       # linear part of pre-activation (bias dropped: constant)
        v, j = z.topk(32, dim=1); keep = v > 0
        Z_lat.append(j[keep].cpu().int()); Z_val.append(v[keep].cpu().half()); Z_pos.append((torch.arange(x.shape[0], device='cuda')[:, None].expand_as(j)[keep] + b * T).cpu().int())
hk.remove()
PRE = torch.cat(PRE).float().numpy(); Z_lat, Z_val, Z_pos = torch.cat(Z_lat).numpy(), torch.cat(Z_val).float().numpy(), torch.cat(Z_pos).numpy()
valid = np.tile(np.arange(T) >= 8, NSEQ); PRE[~valid] = -np.inf
order = np.argsort(Z_pos, kind='stable'); Z_lat, Z_val, Z_pos = Z_lat[order], Z_val[order], Z_pos[order]; starts = np.searchsorted(Z_pos, np.arange(NSEQ * T + 1))
print('tokens', NSEQ * T, 'latent entries', len(Z_lat), flush=True)
# latent top contexts -> semantic embedding per latent (only for latents that we need, computed lazily)
by_lat = np.lexsort((-Z_val, Z_lat)); lat_sorted = Z_lat[by_lat]; lat_starts = np.searchsorted(lat_sorted, np.arange(nlat + 1))
emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda')
def window(t): s, p = divmod(int(t), T); return tok.decode(seqs[s, max(0, p - WIN + 1): p + 1])
LAT_EMB = {}
def lat_emb(js):
    need = [j for j in js if j not in LAT_EMB]
    texts, own = [], []
    for j in need:
        sel = by_lat[lat_starts[j]: lat_starts[j] + 8]
        if len(sel) == 0: LAT_EMB[j] = None; continue
        texts += [window(Z_pos[i]) for i in sel]; own += [j] * len(sel)
    if texts:
        E = emb.encode(texts, batch_size=256, normalize_embeddings=True); own = np.array(own)
        for j in set(own.tolist()): e = E[own == j].mean(0); LAT_EMB[j] = e / np.linalg.norm(e)
    return np.array([LAT_EMB[j] if LAT_EMB[j] is not None else np.zeros(384) for j in js])
rand_t = R.choice(np.where(valid)[0], 400, replace=False); E_rand = emb.encode([window(t) for t in rand_t], batch_size=256, normalize_embeddings=True)
rand_lats = R.choice(np.unique(Z_lat), 300, replace=False); E_rlat = lat_emb(rand_lats.tolist())
BANDS = {'TOP': (99.9, 100), 'STRONG': (99, 99.9), 'MID': (90, 99), 'WEAK': (50, 90)}
Gc = G.cpu().numpy()
def contribs(ts, k):
    rows = []
    for t in ts:
        js, vs = Z_lat[starts[t]:starts[t + 1]], Z_val[starts[t]:starts[t + 1]]; rows.append((js, vs * Gc[js, k]))
    return rows
out = {}; t0 = time.time()
for k, nm in enumerate(names):
    a = PRE[:, k]; v = a[a > 0]
    if len(v) < 2000: continue
    bands = {}
    for b, (lo, hi) in BANDS.items():
        qlo, qhi = np.percentile(v, lo), (np.percentile(v, hi) if hi < 100 else np.inf)
        idx = np.where((a >= qlo) & (a < qhi))[0]; bands[b] = R.permutation(idx)[: NPOS * (2 if b == 'TOP' else 1)]
    tdef, teval = bands['TOP'][: len(bands['TOP']) // 2], bands['TOP'][len(bands['TOP']) // 2:]
    if len(teval) < 20: continue
    # own set: latents covering 80% of positive TOP contribution mass (max 50)
    acc = {}
    for js, cs in contribs(tdef, k):
        for j, c in zip(js, cs):
            if c > 0: acc[j] = acc.get(j, 0.) + c
    srt = sorted(acc.items(), key=lambda x: -x[1]); cum = np.cumsum([c for _, c in srt]) / sum(c for _, c in srt)
    own = set(j for (j, _), cc in zip(srt, cum) if cc <= .8) | {srt[0][0]}; own = set(list(own)[:50])
    Etop = emb.encode([window(t) for t in tdef[:100]], batch_size=256, normalize_embeddings=True); ctop = Etop[:60].mean(0); ctop /= np.linalg.norm(ctop)
    thr_lat = np.quantile(E_rlat @ ctop, .9)
    r = dict(n_own=len(own))
    for b in BANDS:
        ts = teval if b == 'TOP' else bands[b]
        rows = contribs(ts, k); alljs = sorted(set(int(j) for js, _ in rows for j in js)); Ej = dict(zip(alljs, lat_emb(alljs)))
        so, sr, su, pr, topu = [], [], [], [], []
        for js, cs in rows:
            cp = np.clip(cs, 0, None); tot = cp.sum() + 1e-9
            iso = np.array([j in own for j in js]); isr = np.array([(not o) and float(Ej[int(j)] @ ctop) > thr_lat for j, o in zip(js, iso)])
            so.append(cp[iso].sum() / tot); sr.append(cp[isr].sum() / tot); su.append(cp[~iso & ~isr].sum() / tot); pr.append(tot ** 2 / ((cp ** 2).sum() + 1e-12))
            u = np.where(~iso & ~isr, cp, 0); topu.append(int(js[u.argmax()]) if u.max() > 0 else -1)
        vals, cnt = np.unique([t for t in topu if t >= 0], return_counts=True); conc = float(np.sort(cnt)[::-1][:5].sum() / max(len(topu), 1))
        sem = emb.encode([window(t) for t in ts[:60]], batch_size=256, normalize_embeddings=True) @ ctop
        r[b] = dict(own=float(np.median(so)), related=float(np.median(sr)), unrelated=float(np.median(su)), PR=float(np.median(pr)), recur5=conc,
                    ctx_rel=float((sem.mean() - (E_rand @ ctop).mean()) / max((Etop[60:] @ ctop).mean() - (E_rand @ ctop).mean() if len(Etop) > 60 else 1e-6, 1e-6)))
    out[nm] = r
    if len(out) % 20 == 0: print(len(out), 'done %.0fs' % (time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(H, 'w1c_gpt2.json'), 'w'))
summ = {}
for grp, pref in (('neurons', 'n'), ('random_dirs', 'rand')):
    ks = [k for k in out if k.startswith(pref)]
    summ[grp] = {'n': len(ks), **{b: {q: round(float(np.median([out[k][b][q] for k in ks])), 4) for q in out[ks[0]][b]} for b in BANDS}}
print(json.dumps(summ, indent=0)); json.dump(dict(per=out, summary=summ), open(os.path.join(H, 'w1c_gpt2.json'), 'w'))
