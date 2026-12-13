import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
EV = seqs[100:300]; nL = len(downs)
# copyable mask at the PREDICTING position j (target = token j+1)
cop = torch.zeros(EV.shape[0], 127, dtype=torch.bool)
for r in range(EV.shape[0]):
    row = EV[r].tolist(); seen = set()
    for j in range(127):
        cop[r, j] = (row[j], row[j + 1]) in seen
        if j >= 1: seen.add((row[j - 1], row[j]))
cop = cop[:, 8:]
par_native = hasattr(m, 'gpt_neox') and m.config.use_parallel_residual
SAVE = {}
def swap_hooks():
    hs = []
    for i, b in enumerate(blocks):
        if hasattr(b, 'ln_1'):       # GPT-2 sequential -> parallel
            hs.append(b.ln_1.register_forward_pre_hook(lambda mod, a, i=i: SAVE.__setitem__(i, a[0])))
            hs.append(b.ln_2.register_forward_pre_hook(lambda mod, a, i=i: (SAVE[i],) + tuple(a[1:])))
        elif hasattr(b, 'self_attn'):   # Llama-style (Qwen) / OLMo-2 (post-norm, MLP reads residual directly)
            ln_post = b.post_attention_layernorm
            olmo = 'OLMo' in NAME      # OLMo-2 uses post-norm on sublayer outputs; pre-hook target differs
            hs.append(b.register_forward_pre_hook(lambda mod, a, kw, i=i: SAVE.__setitem__(i, (a[0] if a else kw['hidden_states'])), with_kwargs=True))
            hs.append(b.mlp.register_forward_pre_hook(lambda mod, a, i=i, ln=(ln_post if not olmo else None): ((ln(SAVE[i]) if ln is not None else SAVE[i]),)))
        else:                         # Pythia parallel -> sequential
            hs.append(b.attention.register_forward_hook(lambda mod, a, out, i=i: SAVE.__setitem__('att%d' % i, out[0] if isinstance(out, tuple) else out)))
            hs.append(b.register_forward_pre_hook(lambda mod, a, kw, i=i: SAVE.__setitem__(i, (a[0] if a else kw['hidden_states'])), with_kwargs=True))
            hs.append(b.post_attention_layernorm.register_forward_pre_hook(lambda mod, a, i=i: (SAVE[i] + SAVE['att%d' % i],) + tuple(a[1:])))
    return [h for h in hs if h is not None]
def run(swap):
    hs = swap_hooks() if swap else []; R = []
    rec = [[] for _ in range(nL)]
    hk = [d.register_forward_pre_hook(lambda mod, a, i=i: rec[i].append((a[0][:, 8:-1].float().abs() >= st[i]['p90']).float().mean(-1).cpu())) for i, d in enumerate(downs)]
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]
            R.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='none').view(x.shape[0], -1).cpu())
    for h in hs + hk: h.remove()
    R = torch.cat(R); rates = torch.stack([torch.cat(r) for r in rec])          # L x N x 119
    ratio = (rates[:, cop].mean(1) / rates[:, ~cop].mean(1)).numpy()
    return dict(loss_copy=float(R[cop].mean()), loss_other=float(R[~cop].mean()), standdown_per_layer=ratio.round(3).tolist(),
                standdown_mean=float(ratio.mean()), standdown_late=float(ratio[2 * nL // 3:].mean()), loud_rate=float(rates.mean()))
res = dict(model=NAME, parallel_native=bool(par_native), copy_frac=float(cop.float().mean()), native=run(False))
try: res['swapped'] = run(True)
except Exception as e: res['swapped_error'] = repr(e)[:300]
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w29_{TAG}.json'), 'w'), indent=1)
