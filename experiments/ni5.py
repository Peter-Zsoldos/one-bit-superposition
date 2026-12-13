import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from sklearn.cluster import KMeans
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained('google/gemma-2-2b'); m = AutoModelForCausalLM.from_pretrained('google/gemma-2-2b', torch_dtype=torch.bfloat16).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; ids = tok(RAW)['input_ids'][1:300 * 127 + 1]
seqs = torch.cat([torch.full((300, 1), tok.bos_token_id), torch.tensor(ids).view(300, 127)], 1)
class Stop(Exception): pass
res_all = {}
for L in (6, 12, 18):
    lay = m.model.layers[L]; S = {}
    def hk(mod, a): S['x'] = a[0].float(); raise Stop()
    hd = lay.pre_feedforward_layernorm.register_forward_pre_hook(hk)
    sae = SAE.from_pretrained('gemma-scope-2b-pt-res-canonical', f'layer_{L - 1}/width_16k/canonical', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    Wg = lay.mlp.gate_proj.weight.float(); w = lay.pre_feedforward_layernorm.weight.float(); eps = lay.pre_feedforward_layernorm.eps
    rng = np.random.RandomState(L); NEU = torch.tensor(rng.choice(Wg.shape[0], 300, replace=False)); W0 = Wg[NEU].T
    RW = torch.randn(W0.shape[0], 300, generator=torch.Generator().manual_seed(L)); RW = RW / RW.norm(dim=0) * W0.norm(dim=0); W = torch.cat([W0, RW], 1)
    D = sae.W_dec.float(); WD = (D * (1 + w)) @ W
    G, TOP, fvu_n, fvu_d = [], [], 0., 0.
    for b in range(0, 300, 3):
        try: m(seqs[b:b + 3])
        except Stop: pass
        x = S['x'][:, 8:].reshape(-1, D.shape[1]); rms = (x.pow(2).mean(-1, keepdim=True) + eps).sqrt(); g = (x / rms * (1 + w)) @ W
        z = sae.encode(x); rec = sae.decode(z); fvu_n += float(((x - rec) ** 2).sum()); fvu_d += float(((x - x.mean(0)) ** 2).sum())
        k = int((z > 0).sum(1).max()); tv, ti = z.topk(k, -1)
        TOP.append(ti.gather(1, (tv[:, :, None] * WD[ti]).argmax(1)))     # rms > 0 per token does not change argmax                                # (T, 600) top latent per neuron
        G.append(g)
    G = torch.cat(G); TOP = torch.cat(TOP); p90 = G.sort(0).values[int(.9 * (G.shape[0] - 1))]
    Dn = torch.nn.functional.normalize(D, dim=1).numpy(); GR = {gg: torch.tensor(KMeans(gg, n_init=1, random_state=0).fit(Dn).labels_) for gg in (64, 256, 1024)}
    res = {'fvu': fvu_n / fvu_d}; acc = {}
    for n in range(600):
        tops = TOP[G[:, n] >= p90[n], n]
        for gg in (None, 64, 256, 1024):
            lab = tops if gg is None else GR[gg][tops]; u, cnt = torch.unique(lab, return_counts=True); cnt = cnt.sort(descending=True).values.float()
            key = ('real' if n < 300 else 'random') + f'_{gg or "latent"}'; acc.setdefault(key, []).append(float(cnt[0] / cnt.sum()))
    res.update({k: float(np.median(v)) for k, v in acc.items()}); res_all[L] = res
    print('L', L, json.dumps({k: round(v, 3) for k, v in res.items()}), flush=True); hd.remove()
    json.dump(res_all, open(os.path.join(H, 'ni5_gemma.json'), 'w'), indent=1)
