import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
BLUE, GRAY, ORANGE, AQUA, INK, INK2 = '#257de0', '#b3b3b3', '#f47230', '#00b894', '#191919', '#666666'
plt.rcParams.update({'font.size': 12, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for a in ax: a.set_axis_off()
# 1: one number, two ranges
a = ax[0]; a.set_xlim(-1.2, 3.2); a.set_ylim(-1.2, 1.6)
x = np.linspace(-3, 3, 400); g = x * 0.5 * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
a.plot(x * .9 + .6, g * .55 - .3, color=INK2, lw=1.5)
a.add_patch(plt.Rectangle((-1.15, -.5), 1.75, .16, color=ORANGE, lw=0)); a.add_patch(plt.Rectangle((.6, -.5), .8, .16, color=AQUA, lw=0)); a.add_patch(plt.Rectangle((1.4, -.5), 1.75, .16, color=BLUE, lw=0))
a.text(-.3, -.85, 'quiet $-$', ha='center', color=INK); a.text(1.0, -.85, 'quiet +', ha='center', color=INK); a.text(2.3, -.85, 'loud', ha='center', color=INK)
a.text(1.0, 1.45, '1  one number, two ranges', ha='center', fontsize=13, color=INK, weight='bold')
# 2: quiet bit = interference
a = ax[1]; a.set_xlim(-1.5, 1.5); a.set_ylim(-1.2, 1.6); a.set_aspect('equal', adjustable='box')
a.plot([-1.3, 1.3], [0, 0], color=INK2, lw=1, ls='--')
a.add_patch(FancyArrowPatch((0, 0), (0, 1.05), arrowstyle='-|>', mutation_scale=16, color=BLUE, lw=2.5))
rng = np.random.default_rng(3)
for ang in np.deg2rad([8, 30, 157, 172, 185, 200, 352, 335]):
    a.add_patch(FancyArrowPatch((0, 0), (np.cos(ang) * .9, np.sin(ang) * .9), arrowstyle='-|>', mutation_scale=10, color=GRAY, lw=1.3))
a.text(0, 1.45, '2  the quiet bit is interference', ha='center', fontsize=13, color=INK, weight='bold')
a.text(.12, 1.0, 'neuron', color=BLUE, fontsize=11); a.text(1.0, -.62, 'other concepts', color=INK2, fontsize=11, ha='center')
# 3: many bits -> twenty questions
a = ax[2]; a.set_xlim(0, 11); a.set_ylim(-1.2, 1.6 * 11 / 4)
a.set_ylim(-3.3, 4.4)
B = rng.random((6, 10)) > .5
for i in range(6):
    for j in range(10): a.add_patch(plt.Rectangle((j * .45, 2.2 - i * .45), .38, .38, color=AQUA if B[i, j] else ORANGE, lw=0))
a.add_patch(FancyArrowPatch((4.8, .9), (6.3, .9), arrowstyle='-|>', mutation_scale=16, color=INK2, lw=1.5))
F = np.zeros(30, bool); F[[3, 11, 17, 26]] = True
for k in range(30):
    r, c = divmod(k, 6); a.add_patch(plt.Circle((6.9 + c * .65, 2.4 - r * .65), .2, color=BLUE if F[k] else '#e6e6e6', lw=0))
a.text(2.1, -.8, 'thousands of quiet bits', ha='center', color=INK, fontsize=11); a.text(8.5, -.8, 'which concepts are on', ha='center', color=INK, fontsize=11)
a.text(5.5, 3.95, '3  many bits carry the context', ha='center', fontsize=13, color=INK, weight='bold')
fig.tight_layout(); fig.savefig('paper/fig/fig0_overview.pdf'); fig.savefig('post/fig_overview.png', dpi=160); print('ok')
