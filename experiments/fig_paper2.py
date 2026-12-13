# Two added paper figures: context swap (Fig ctx) and activation sparsity (Fig sparse). No titles; meaning in captions.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, GRAY, ORANGE, INK, INK2 = '#257de0', '#999999', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
def shares(f):
    d = json.load(open(f)); out = []
    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if 'share' in k and isinstance(x, (int, float)): out.append(x)
                walk(x)
    walk(d); return out
# Fig ctx: same-token-other-document swap damage as a share of random-token swap damage, three layers per model
M = [('GPT-2', 'x2_gpt2.json'), ('Pythia-160m', 'x2_pythia-160m.json'), ('Qwen2.5-1.5B', 'x2_Qwen2.5-1.5B-Instruct.json'),
     ('Qwen2.5-7B', 'x2_Qwen2.5-7B-Instruct_q4.json'), ('Qwen3-1.7B', 'x2_Qwen3-1.7B.json'), ('Gemma-2-2B', 'x2_gemma-2-2b.json')]
fig, a = plt.subplots(figsize=(3.4, 2.3)); y = np.arange(len(M))[::-1]
for yi, (name, f) in zip(y, M):
    s = shares(f); a.plot([min(s), max(s)], [yi, yi], color=GRAY, lw=1.5, zorder=1)
    a.scatter(s, [yi] * len(s), s=40, color=BLUE, edgecolor='white', linewidth=1.5, zorder=2)
a.set_yticks(y); a.set_yticklabels([m[0] for m in M]); a.tick_params(axis='y', length=0)
a.set_xlim(0, 1); a.set_xlabel('damage of a same-word swap\n(share of a random-word swap)')
fig.tight_layout(); fig.savefig('paper/fig/fig4_context.pdf'); plt.close(fig)
# Fig sparse: ARC accuracy and divergence vs share of activations dropped (Qwen3-1.7B)
d = json.load(open('tk2_Qwen3-1.7B.json')); S = [.4, .5, .6, .7]; X = [100 * s for s in S]
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.4))
for key, c, lab in (('zero', ORANGE, 'zero'), ('mean', GRAY, 'one constant'), ('bit', BLUE, 'one bit')):
    acc = [100 * d[f'{key}_s{s}']['arc'] for s in S]; kl = [d[f'{key}_s{s}']['KL'] for s in S]
    ax[0].plot(X, acc, color=c, lw=2, marker='o', ms=6, mec='white', mew=1.5); ax[1].plot(X, kl, color=c, lw=2, marker='o', ms=6, mec='white', mew=1.5)
    ax[0].annotate(lab, (X[-1], acc[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
    ax[1].annotate(lab, (X[-1], kl[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
ax[0].axhline(100 * d['clean']['arc'], color=INK2, lw=.8, ls=':'); ax[0].annotate('intact', (80, 100 * d['clean']['arc']), xytext=(0, 3), textcoords='offset points', ha='right', fontsize=9, color=INK2)
ax[0].set_ylabel('ARC-Challenge accuracy (%)'); ax[1].set_ylabel('divergence (nats)')
for a in ax: a.set_xlabel('MLP activations dropped (%)'); a.set_xticks(X); a.set_xlim(38, 80)
fig.tight_layout(); fig.savefig('paper/fig/fig5_sparsity.pdf'); plt.close(fig)
print('ok')
