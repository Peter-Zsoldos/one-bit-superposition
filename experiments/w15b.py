import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6; NL = 1000
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000])['input_ids']; seqs = torch.tensor(ids[:250 * 128]).view(250, 128)
mlp = m.transformer.h[L].mlp; Wout = mlp.c_proj.weight.detach()            # 3072 x 768
cap = {}; h1 = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); h2 = mlp.register_forward_hook(lambda mod, a, o: cap.__setitem__('o', o.detach()))
A, Z = [], []
with torch.no_grad():
    for b in range(0, 250, 10):
        m(seqs[b:b + 10].cuda()); a = cap['a'][:, 8:].reshape(-1, 3072); o = cap['o'][:, 8:].reshape(-1, 768)
        A.append(a.half()); Z.append(sae.encode(o - o.mean(-1, keepdim=True)).half())
h1.remove(); h2.remove(); A = torch.cat(A).float(); Z = torch.cat(Z); N = A.shape[0]
p90 = torch.quantile(A[torch.randperm(N)[:20000]].abs(), .9, 0); strong = A.abs() >= p90
rate = (Z > 0).float().mean(0); lat = torch.argsort(rate, descending=True)[:NL]
Wenc = sae.W_enc.detach().float()                                         # 768 x 32k
def analyse(U, fire):          # discriminative contribution per neuron
    out = []
    for k in range(U.shape[1]):
        fk = fire[:, k]
        if fk.sum() < 30 or (~fk).sum() < 30: continue
        cf = (A[fk] * U[:, k][None]).mean(0); cn = (A[~fk][:20000] * U[:, k][None]).mean(0); d = (cf - cn).abs()
        srt = d.sort(descending=True).values.cumsum(0) / (d.sum() + 1e-9); k80 = int((srt < .8).sum()) + 1
        sfrac = strong[fk].float().mean(0); sshare = float((d * (sfrac > .5)).sum() / (d.sum() + 1e-9))
        out.append((k80, sshare))
    o = np.array(out); return dict(n=len(o), k80_d=float(np.median(o[:, 0])), k80_q25=float(np.quantile(o[:, 0], .25)), strong_share_d=float(np.median(o[:, 1])))
with torch.no_grad():
    U = Wout @ Wenc[:, lat]; res = {'sae': analyse(U, Z[:, lat] > 0)}
    R = torch.randn(768, NL, device='cuda'); R /= R.norm(dim=0); Ur = Wout @ R; proj = (A @ Ur)
    thr = torch.stack([torch.quantile(proj[:20000, k], 1 - rate[lat][k].clamp_min(1e-3)) for k in range(NL)])
    res['random'] = analyse(Ur, proj > thr[None])
res['T2b'] = bool(res['sae']['k80_d'] <= 50 and res['sae']['k80_d'] <= .3 * res['random']['k80_d'] and res['sae']['strong_share_d'] >= .6)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w15b_gpt2_L{L}.json'), 'w'), indent=1)
