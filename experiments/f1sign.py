import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('# calibrate per-neuron')])
torch.set_grad_enabled(False); torch.manual_seed(0); EV = seqs[0:120].cuda(); res = {}
for L in (2, 6, 10):
    sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cuda'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    S = {}; MODE = {'m': None}
    def ln_hook(mod, a):
        if MODE['m'] is None: return None
        x = a[0]; xr = sae.decode(sae.encode(x.reshape(-1, x.shape[-1]))).reshape(x.shape); return (xr,)
    def h_hook(mod, a):
        h = a[0]
        if MODE['m'] is None: S['h0'] = h.clone(); return None
        h0 = S['h0']; m = MODE['m']
        if m == 'sae': S['hs'] = h.clone(); return None
        q = h0.abs() < P90; flip = q & ((h0 > 0) != (h > 0))
        if m == 'fliprep': sel = flip
        elif m == 'randrep':
            cand = q & ~flip; k = int(flip.sum()); idx = torch.nonzero(cand.flatten())[torch.randperm(int(cand.sum()), device='cuda')[:k]].flatten()
            sel = torch.zeros(cand.numel(), dtype=torch.bool, device='cuda'); sel[idx] = True; sel = sel.view_as(cand)
        elif m == 'loudrep': sel = ~q
        return (torch.where(sel, h0, h),)
    h1 = blocks[L].ln_2.register_forward_pre_hook(ln_hook); h2 = downs[L].register_forward_pre_hook(h_hook)
    acc = []; MODE['m'] = None
    for b in range(0, 40, 10): m(EV[b:b + 10]); acc.append(S['h0'].reshape(-1, S['h0'].shape[-1]))
    P90 = torch.cat(acc).abs().quantile(.9, 0); r = {k: 0. for k in ('sae', 'fliprep', 'randrep', 'loudrep')}; fq, fl = [], []
    for b in range(40, 120, 10):
        x = EV[b:b + 10]; MODE['m'] = None; lp0 = torch.log_softmax(m(x).logits[:, 8:-1].float(), -1)
        for k in r:
            MODE['m'] = k; lp = torch.log_softmax(m(x).logits[:, 8:-1].float(), -1); r[k] += float((lp0.exp() * (lp0 - lp)).sum(-1).mean()) / 8
            if k == 'sae':
                h0, hs = S['h0'], S['hs']; q = h0.abs() < P90; fl_ = (h0 > 0) != (hs > 0); fq.append(float(fl_[q].float().mean())); fl.append(float(fl_[~q].float().mean()))
        MODE['m'] = None
    h1.remove(); h2.remove()
    r.update(flip_rate_quiet=float(np.mean(fq)), flip_rate_loud=float(np.mean(fl)), fliprep_cut=1 - r['fliprep'] / r['sae'], randrep_cut=1 - r['randrep'] / r['sae'], loudrep_cut=1 - r['loudrep'] / r['sae'])
    res[L] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True); del sae; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(H, 'f1sign_gpt2.json'), 'w'), indent=1)
