# Clean paper figures: no titles, no in-plot text beyond axis labels; meaning goes in LaTeX captions.
import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, GRAY, ORANGE, AQUA, INK, INK2 = '#257de0', '#b3b3b3', '#f47230', '#00b894', '#191919', '#666666'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
# Fig 1: one neuron's activation distribution, three ranges
d = np.load('fig/fig_quiet_data.npz'); h = d['Ah']; p = float(d['Ap'])
fig, a = plt.subplots(figsize=(4.2, 2.4))
bins = np.linspace(h.min(), h.max(), 90)
for msk, c in ((h >= p, BLUE), ((h < p) & (h < 0), ORANGE), ((h < p) & (h >= 0), AQUA)): a.hist(h[msk], bins=bins, color=c, linewidth=0)
a.set_yscale('log'); a.set_xlabel('activation $h$'); a.set_ylabel('tokens')
fig.tight_layout(); fig.savefig('paper/fig/fig1_neuron.pdf'); plt.close(fig)
# Fig 2: repair by fill, nine models (numbers from w32_*.json / post table)
M = [('GPT-2', .85, .93), ('Pythia-160m', .65, .91), ('Gemma-2-2B', .79, .91), ('Qwen3-1.7B', .66, .91), ('OLMo-2-1B', .54, .86),
     ('Qwen2.5-7B', .22, .85), ('Qwen2.5-1.5B', .21, .83), ('Qwen2.5-3B', .10, .80), ('SmolLM2-1.7B', -.06, .77)]
fig, a = plt.subplots(figsize=(4.2, 3.0)); y = np.arange(len(M))[::-1]; w = .38
a.barh(y + w / 2 + .01, [m[2] for m in M], w, color=BLUE, linewidth=0); a.barh(y - w / 2 - .01, [m[1] for m in M], w, color=GRAY, linewidth=0)
a.set_yticks(y); a.set_yticklabels([m[0] for m in M]); a.axvline(0, color=INK2, lw=.8); a.set_xlim(-.1, 1); a.set_xlabel('share of deletion damage repaired')
a.tick_params(axis='y', length=0); fig.tight_layout(); fig.savefig('paper/fig/fig2_onebit.pdf'); plt.close(fig)
# Fig 3: twenty questions, small multiples
plt.rcParams.update({'font.size': 13})
order = [('gpt2', 'GPT-2'), ('pythia-160m', 'Pythia-160m'), ('OLMo-2-0425-1B-Instruct', 'OLMo-2-1B'), ('Qwen2.5-1.5B-Instruct', 'Qwen2.5-1.5B'), ('Qwen3-1.7B', 'Qwen3-1.7B'), ('gemma-2-2b', 'Gemma-2-2B')]
fig, ax = plt.subplots(1, 6, figsize=(12, 2.6), sharex=True, sharey=True); K = [16, 64, 256, 1024, 3072]
for a, (f, name) in zip(ax.flat, order):
    r = json.load(open(f'r1m_{f}_later.json'))
    a.plot(K, [r['random_hyperplane_bits'][str(k)] for k in K], color=GRAY, lw=2, marker='o', ms=4)
    a.plot(K, [r['quiet_bits'][str(k)] for k in K], color=BLUE, lw=2, marker='o', ms=4)
    a.axhline(.5, color=INK2, lw=.8, ls=':'); a.set_xscale('log'); a.set_ylim(.48, .84); a.set_xticks([16, 256, 3072]); a.set_xticklabels(['16', '256', '3072'])
    a.set_title(name, fontsize=13, color=INK, pad=4)
for a in ax: a.set_xlabel('neurons used')
ax[0].set_ylabel('AUROC')
fig.tight_layout(); fig.savefig('paper/fig/fig3_questions.pdf'); plt.close(fig)
print('ok')
