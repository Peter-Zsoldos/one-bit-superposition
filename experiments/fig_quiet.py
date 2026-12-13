# Explanatory figure: what loud and quiet look like for one important neuron (GPT-2 L6, Qwen L14) + W42 training curve
import os, json, re, numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0)
BLUE, ORANGE, AQUA, INK, INK2 = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
from datasets import load_dataset
txt = None if os.path.exists(os.path.join(H, 'fig', 'fig_quiet_data.npz')) else '\n'.join(t for t in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation')['text'] if len(t) > 200)[:400000]
def grab(name, L, gated):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    ids = torch.tensor(tok(txt)['input_ids'][:40 * 128]).view(40, 128)
    blk = (m.transformer.h if hasattr(m, 'transformer') else m.model.layers)[L]; S = {}
    if gated:
        blk.mlp.gate_proj.register_forward_hook(lambda mo, a, o: S.__setitem__('g', o)); blk.mlp.up_proj.register_forward_hook(lambda mo, a, o: S.__setitem__('u', o))
        blk.mlp.down_proj.register_forward_pre_hook(lambda mo, a: S.__setitem__('h', a[0])); Wd = blk.mlp.down_proj.weight.T
    else:
        blk.mlp.c_fc.register_forward_hook(lambda mo, a, o: S.__setitem__('g', o)); blk.mlp.c_proj.register_forward_pre_hook(lambda mo, a: S.__setitem__('h', a[0])); Wd = blk.mlp.c_proj.weight
    G, U, Hh = [], [], []
    with torch.no_grad():
        for r in range(0, 40, 4):
            m(ids[r:r + 4]); G.append(S['g'][:, 8:].reshape(-1, S['g'].shape[-1])); Hh.append(S['h'][:, 8:].reshape(-1, S['h'].shape[-1]))
            if gated: U.append(S['u'][:, 8:].reshape(-1, S['u'].shape[-1]))
    G, Hh = torch.cat(G), torch.cat(Hh); U = torch.cat(U) if gated else None
    p90 = Hh.abs().quantile(.9, 0) if Hh.shape[0] < 16000000 else None
    w = Hh.abs() < p90; mp = (Hh * (w & (Hh >= 0))).sum(0) / (w & (Hh >= 0)).sum(0).clamp_min(1); mn = (Hh * (w & (Hh < 0))).sum(0) / (w & (Hh < 0)).sum(0).clamp_min(1)
    imp = (mp - mn).abs() * Wd.norm(dim=1)
    side = (G < 0).float().mean(0); ok = (side > .05) & (side < .3) if gated else (side > .6) & (side < .95)
    imp = torch.where(ok, imp, torch.zeros_like(imp)); j = int(imp.argmax())
    return dict(g=G[:, j].numpy(), u=None if U is None else U[:, j].numpy(), h=Hh[:, j].numpy(), p90=float(p90[j]), j=j)
CACHE = os.path.join(H, 'fig', 'fig_quiet_data.npz')
if os.path.exists(CACHE):
    c = np.load(CACHE); A = dict(g=c['Ag'], u=None, h=c['Ah'], p90=float(c['Ap']), j=int(c['Aj'])); B = dict(g=c['Bg'], u=c['Bu'], h=c['Bh'], p90=float(c['Bp']), j=int(c['Bj']))
else:
    A = grab('gpt2', 6, False); B = grab('Qwen/Qwen2.5-1.5B-Instruct', 14, True)
    np.savez(CACHE, Ag=A['g'], Ah=A['h'], Ap=A['p90'], Aj=A['j'], Bg=B['g'], Bu=B['u'], Bh=B['h'], Bp=B['p90'], Bj=B['j'])
json.dump({k: {kk: (vv if not isinstance(vv, np.ndarray) else None) for kk, vv in d.items()} for k, d in (('gpt2', A), ('qwen', B))}, open(os.path.join(H, 'fig', 'fig_quiet_meta.json'), 'w'))
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
for a in ax.flat:
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    a.tick_params(colors=INK, labelsize=12); a.grid(alpha=.15)
def regions(h, p):
    loud = np.abs(h) >= p; return loud, (~loud) & (h < 0), (~loud) & (h >= 0)
# (a) GPT-2: activation function with data
z = A['g']; h = A['h']; loud, qn, qp = regions(h, A['p90']); zz = np.linspace(min(z.min(), -4), max(z.max(), 4), 400)
gelu = 0.5 * zz * (1 + np.tanh(.79788456 * (zz + .044715 * zz ** 3)))
a = ax[0, 0]; a.plot(zz, gelu, color=INK2, lw=2, zorder=1)
for msk, c, lab in ((loud, BLUE, 'loud (top 10%)'), (qn, ORANGE, 'quiet, negative side'), (qp, AQUA, 'quiet, positive side')):
    a.scatter(z[msk][:3000], h[msk][:3000], s=8, color=c, alpha=.6, label=lab, zorder=2, edgecolors='none')
a.set_xlabel('neuron input z', color=INK, fontsize=14); a.set_ylabel('neuron output GELU(z)', color=INK, fontsize=14)
a.set_title('a', loc='left', fontsize=18, fontweight='bold', color=INK)
# (b) GPT-2 output histogram
a = ax[0, 1]; bins = np.linspace(h.min(), h.max(), 120)
for msk, c in ((loud, BLUE), (qn, ORANGE), (qp, AQUA)): a.hist(h[msk], bins=bins, color=c, alpha=.85)
a.set_yscale('log'); a.axvline(A['p90'], color=INK2, ls='--', lw=1); a.set_xlabel('neuron output', color=INK, fontsize=14); a.set_ylabel('tokens (log scale)', color=INK, fontsize=14)
a.set_title('b', loc='left', fontsize=18, fontweight='bold', color=INK)
# (c) Qwen gate vs u
g, u, h2 = B['g'], B['u'], B['h']; loud2, qn2, qp2 = regions(h2, B['p90']); closed = g < 0
a = ax[1, 0]; idx = np.random.RandomState(0).permutation(len(g))[:6000]
sets = ((loud2, BLUE, 'loud'), (closed & ~loud2 & (u > 0), ORANGE, 'quiet, gate closed, u > 0 (output slightly negative)'), (closed & ~loud2 & (u <= 0), AQUA, 'quiet, gate closed, u < 0 (output slightly positive)'), (~closed & ~loud2, '#9c9c9c', 'quiet, gate open, small value'))
for msk, c, lab in sets:
    k = idx[msk[idx]]; a.scatter(g[k], u[k], s=6, color=c, alpha=.6, label=lab, edgecolors='none')
a.axvline(0, color=INK2, lw=1); a.axhline(0, color=INK2, lw=.6)
a.set_xlabel('gate g  (closed when g < 0)', color=INK, fontsize=14); a.set_ylabel('value u', color=INK, fontsize=14)
a.set_title('c', loc='left', fontsize=18, fontweight='bold', color=INK)
a = ax[1, 1]; bins = np.linspace(np.quantile(h2, .0005), np.quantile(h2, .9995), 140)
for msk, c, _ in sets: a.hist(h2[msk], bins=bins, color=c, alpha=.8)
a.set_yscale('log'); a.axvline(B['p90'], color=INK2, ls='--', lw=1); a.axvline(-B['p90'], color=INK2, ls='--', lw=1)
a.set_xlabel('neuron output SiLU(g) * u', color=INK, fontsize=14); a.set_ylabel('tokens (log scale)', color=INK, fontsize=14)
a.set_title('d', loc='left', fontsize=18, fontweight='bold', color=INK)
# (e) training curve W42
st = ['step512', 'step2000', 'step8000', 'step33000', 'step100000', None]; xs = [512, 2000, 8000, 33000, 100000, 143000]
Z, S = [], []
for s_ in st:
    d = json.load(open(os.path.join(H, 'w40_pythia-160m' + (f'_{s_}' if s_ else '') + '.json'))); Z.append(d['Z']); S.append(d['S'])
a = ax[0, 2]; a.plot(xs, Z, color=ORANGE, lw=2, marker='o', ms=6, label='quiet part deleted')
a.plot(xs, S, color=BLUE, lw=2, marker='o', ms=6, label='quiet part replaced by 1 bit')
a.set_xscale('log'); a.set_xlabel('training step (Pythia-160m)', color=INK, fontsize=14); a.set_ylabel('damage (KL to intact model)', color=INK, fontsize=14)
a.set_title('e', loc='left', fontsize=18, fontweight='bold', color=INK)
# (f) summary bars: recovery of sign vs constant across models
mods = [('GPT-2', 'w32_gpt2.json'), ('Pythia-160m', 'w32_pythia-160m.json'), ('Qwen-1.5B', 'w32_Qwen2.5-1.5B-Instruct.json'), ('Qwen-3B', 'w32_Qwen2.5-3B-Instruct.json'), ('SmolLM2', 'w32_SmolLM2-1.7B-Instruct.json'), ('OLMo-1B', 'w32_OLMo-2-0425-1B-Instruct.json')]
names, rc, rs = [], [], []
for n_, f in mods:
    if os.path.exists(os.path.join(H, f)):
        d = json.load(open(os.path.join(H, f))); names.append(n_); rc.append(d['recovery_KL_wmean_vs_zero']); rs.append(d['recovery_KL_sign_vs_zero'])
a = ax[1, 2]; x = np.arange(len(names)); wdt = .38
a.bar(x - wdt / 2 - .01, rc, wdt, color=ORANGE, label='one average value per neuron')
a.bar(x + wdt / 2 + .01, rs, wdt, color=BLUE, label='1 bit per neuron (which side / sign)')
a.axhline(0, color=INK2, lw=.8); a.set_xticks(x); a.set_xticklabels(names, rotation=30, ha='right', fontsize=12)
a.set_ylabel('share of damage repaired', color=INK, fontsize=14); a.set_ylim(-.15, 1.05)
a.set_title('f', loc='left', fontsize=18, fontweight='bold', color=INK)
rows = '\n'.join(f'{n_} & {c_:.0%} & {s_:.0%} \\\\' for n_, c_, s_ in zip(names, rc, rs)).replace('%', r'\%')
trows = '\n'.join(f'{x_:,} & {z_:.2f} & {s2:.2f} & {1 - s2 / z_:.0%} \\\\' for x_, z_, s2 in zip(xs, Z, S)).replace('%', r'\%')
tex = r'''% generated by fig_quiet.py
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{fig/fig_quiet.pdf}
\caption{\textbf{a} GPT-2 layer 6, neuron @JA@: input $z$ vs output GELU$(z)$ (grey curve); blue = loud (top 10\% of $|h|$), orange = quiet with $h<0$, green = quiet with $h\ge0$.
\textbf{b} Same neuron, output histogram (log scale); dashed line = loud threshold.
\textbf{c} Qwen2.5-1.5B layer 14, neuron @JB@: gate $g$ vs value $u$; blue = loud, green = quiet with closed gate and $u<0$, grey = quiet with open gate.
\textbf{d} Same neuron, histogram of SiLU$(g)\,u$, same colours; dashed lines = $\pm$ loud threshold.
\textbf{e} Pythia-160m over training: damage (KL to intact model) when the quiet part is deleted (orange) or replaced by one bit per neuron (blue).
\textbf{f} Share of the deletion damage repaired by one average value per neuron (orange) or one bit per neuron (blue), all layers at once.}
\label{fig:quiet}\end{figure*}

\begin{table}[t]\centering\small
\begin{tabular}{lcc}\toprule
Model & average value & 1 bit \\\midrule
@ROWS@
\bottomrule\end{tabular}
\hspace{1em}
\begin{tabular}{rccc}\toprule
Step & KL deleted & KL 1 bit & repaired \\\midrule
@TROWS@
\bottomrule\end{tabular}
\caption{Left: share of the deletion damage repaired (panel f). Right: Pythia-160m training checkpoints (panel e).}
\label{tab:quiet}\end{table}
'''.replace('@JA@', str(A['j'])).replace('@JB@', str(B['j'])).replace('@ROWS@', rows).replace('@TROWS@', trows)
open(os.path.join(H, 'fig', 'fig_quiet.tex'), 'w', encoding='utf-8').write(tex)
fig.savefig(os.path.join(H, 'fig', 'fig_quiet.png'), dpi=150); fig.savefig(os.path.join(H, 'fig', 'fig_quiet.pdf')); print('saved')
