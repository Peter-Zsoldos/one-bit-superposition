import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); BS = 8
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
cal, ev = seqs[:200], seqs[200:300]
def ce(hook_mod=None, pre=None, post=None):
    hs = []
    if pre: hs.append(hook_mod.register_forward_pre_hook(pre))
    if post: hs.append(hook_mod.register_forward_hook(post))
    L, fve_num, fve_den = [], 0., 0.
    with torch.no_grad():
        for b in range(0, 100, BS):
            x = ev[b:b + BS].cuda(); lg = m(x).logits.float()[:, 8:-1]; L.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    for h in hs: h.remove()
    return float(np.mean(L))
base = ce(); out = {'base': base}
for L in (2, 6, 10):
    mlp = m.transformer.h[L].mlp; cp = mlp.c_proj; Wout = cp.weight.detach()   # 3072 x 768
    cap = {}; h = cp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); S = []
    with torch.no_grad():
        for b in range(0, 200, BS): m(cal[b:b + BS].cuda()); S.append(cap['a'][:, 8:].reshape(-1, 3072))
    h.remove(); S = torch.cat(S); c = S.mean(0); cp_ = torch.where(S >= 0, S, torch.nan).nanmean(0).nan_to_num(0); cn_ = torch.where(S < 0, S, torch.nan).nanmean(0).nan_to_num(0)
    wn = Wout.norm(dim=1)
    stats = {}
    def mk(k, sign):
        def pre(mod, a):
            x = a[0].clone(); v = x[:, 8:]; fill = torch.where(v >= 0, cp_, cn_) if sign else c.expand_as(v)
            score = (v - fill).abs() * wn; thr = score.topk(k, dim=-1).values[..., -1:]
            x[:, 8:] = torch.where(score >= thr, v, fill); return (x,)
        return pre
    r = {}
    for k in (8, 16, 32, 64, 128, 256):
        r[f'N{k}'] = ce(cp, pre=mk(k, False)) - base; r[f'N{k}_sign'] = ce(cp, pre=mk(k, True)) - base
    r['ALLCONST'] = ce(cp, pre=lambda mod, a: (torch.cat([a[0][:, :8], c.expand_as(a[0][:, 8:])], 1),)) - base
    for sz in ('32k', '128k'):
        sae = SAE.from_pretrained(f'gpt2-small-mlp-out-v5-{sz}', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
        def post(mod, a, o, sae=sae):
            y = o.clone(); v = y[:, 8:]; mu = v.mean(-1, keepdim=True); rec = sae.decode(sae.encode(v - mu)) + mu
            y[:, 8:] = rec; return y
        r[f'SAE{sz}'] = ce(mlp, post=post) - base
        with torch.no_grad():   # L0 check
            o = []; hh = mlp.register_forward_hook(lambda mod, a, oo: o.append(oo.detach())); m(ev[:8].cuda()); hh.remove(); v = o[0][:, 8:]; z = sae.encode(v - v.mean(-1, keepdim=True)); r[f'SAE{sz}_L0'] = float((z > 0).sum(-1).float().mean())
            rec = sae.decode(z); r[f'SAE{sz}_FVE'] = float(1 - ((rec - (v - v.mean(-1, keepdim=True))) ** 2).sum() / ((v - v.mean(-1, keepdim=True) - (v - v.mean(-1, keepdim=True)).mean((0, 1))) ** 2).sum())
        del sae; torch.cuda.empty_cache()
    out[f'L{L}'] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
    json.dump(out, open(os.path.join(H, 'w9_gpt2.json'), 'w'), indent=1)
