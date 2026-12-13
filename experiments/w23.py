import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; Q = {'gpt2': .2, 'pythia-160m': .1}[TAG]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('EV = seqs[100:300]')]
exec(src)
EV = seqs[100:220]; y = EV[:, 9:].reshape(-1)
P = [t for t in range(len(tok)) if tok.decode([t]).strip() in (',', '.', ';', ':') and len(tok.decode([t]).strip()) == 1][:40]
Pt = torch.tensor(P).cuda(); ispunct = torch.isin(y, torch.tensor(P))
def run(hooks_fn=None):
    hs = hooks_fn() if hooks_fn else []; ce, mass = [], []; torch.manual_seed(1)
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].cuda(); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); lp = lp.reshape(-1, lp.shape[-1])
            yy = x[:, 9:].reshape(-1); ce.append(-lp.gather(1, yy[:, None])[:, 0].cpu()); mass.append(lp[:, Pt].exp().sum(-1).cpu())
    for h in hs: h.remove()
    return torch.cat(ce), torch.cat(mass)
ce0, m0 = run(); ceL, mL = run(lambda: lesion('headline', Q))
res = dict(n_punct=int(ispunct.sum()), mass_clean_punct=float(m0[ispunct].mean()), mass_les_punct=float(mL[ispunct].mean()), mass_clean_other=float(m0[~ispunct].mean()), mass_les_other=float(mL[~ispunct].mean()),
           dCE_punct_lesion=float((ceL - ce0)[ispunct].mean()), dCE_other_lesion=float((ceL - ce0)[~ispunct].mean()))
res['mass_rise_other_over_punct'] = (res['mass_les_other'] - res['mass_clean_other']) / max(res['mass_les_punct'] - res['mass_clean_punct'], 1e-9)
print(res, flush=True)
# direct effect of each neuron on punctuation logits
WU = m.get_output_embeddings().weight.detach().float()              # vocab x d
eff = []
for i, d in enumerate(downs):
    Wd = d.weight.detach().float()
    Wn = Wd if Wd.shape[0] != WU.shape[1] else Wd.T     # neurons x d_model (GPT-2 Conv1D: (d_ff, d_model); NeoX Linear: (d_model, d_ff))
    if Wn.shape[1] != WU.shape[1]: Wn = Wd.T
    lo = Wn @ WU.T; e = lo[:, Pt].mean(1) - lo.mean(1); eff.append(e)
eff = torch.stack(eff)                              # layers x d_ff
flat = eff.flatten(); order = torch.argsort(flat)    # most negative first = suppressors
nL, dff = eff.shape
def lesion_set(idx):
    sel = torch.zeros(nL, dff, dtype=torch.bool, device='cuda'); sel.view(-1)[idx] = True
    def mk(i):
        s = st[i]; msk = sel[i]
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); strong = (v.abs() >= s['p90']) & msk; sm = torch.where(v >= 0, s['mp'], s['mn'])
            x = x.clone(); x[:, 8:] = torch.where(strong, sm, v).to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    return lambda: [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)]
g = torch.Generator().manual_seed(0); res['k'] = {}
for k in (10, 50, 200):
    ceS, _ = run(lesion_set(order[:k].cuda())); ceR, _ = run(lesion_set(torch.randperm(nL * dff, generator=g)[:k].cuda()))
    res['k'][k] = dict(supp_dCE_punct=float((ceS - ce0)[ispunct].mean()), supp_dCE_other=float((ceS - ce0)[~ispunct].mean()), rand_dCE_punct=float((ceR - ce0)[ispunct].mean()), rand_dCE_other=float((ceR - ce0)[~ispunct].mean()))
    print(k, res['k'][k], flush=True)
res['top_suppressors'] = [(int(i) // dff, int(i) % dff, float(flat[i])) for i in order[:15]]
gain = -res['dCE_punct_lesion']
res['H_STOP'] = bool(res['mass_rise_other_over_punct'] >= .5 and gain > 0 and -res['k'][50]['supp_dCE_punct'] >= .5 * gain and -res['k'][50]['rand_dCE_punct'] <= .1 * gain)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w23_{TAG}.json'), 'w'), indent=1)
