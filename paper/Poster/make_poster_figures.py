"""Poster figures for the OPT 2026 poster (61 x 85 cm, portrait).

Every figure is redrawn from the result files already in src/results -- no new runs. The plotting
logic is ported from the notebook cells of src/ICML_submission_code.ipynb that write
well_benchmarks.png, well_entry_time.png, double_well_comparison.png, quadruple_well_comparison.png,
lj_energy_gap.png, particle_sweep.png and transformer_depth.png; only the figure size (set to the
printed size, so 1 pt in matplotlib is 1 pt on the poster), the font sizes and the output format
(vector PDF) change. Two figures are new illustrations with no data: the reduced-potential plot
(the paper's formula for u(r)) and the sign-switch cartoon.

Run with any Python that has numpy, pandas, matplotlib, scipy and sympy (src/potentials.py needs
sympy); the script changes into src/ itself so the relative 'results/...' paths resolve:

    python paper/Poster/make_poster_figures.py
"""
import collections
import csv
import os
import pickle as pkl
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'src'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

os.chdir(SRC)
sys.path.insert(0, str(SRC))

from viz import (BASELINE_STYLE, _load_point, baseline_series, plot_entry_time_comparison,  # noqa: E402
                 plot_reached_fraction_comparison, use_paper_style)
from potentials import (LJ_GLOBAL_MINIMA, asymmetric_double_well,  # noqa: E402
                        unbalanced_quadruple_well_setting)
from run_experiments_resumable import DOUBLE_WELL_TILT, ALGO_NAMES as WELL_ALGO_NAMES  # noqa: E402
from run_lennard_jones import ALGO_NAMES as LJ_ALGO_NAMES  # noqa: E402
from run_particle_sweep import N_VALUES  # noqa: E402

# Mirrors run_transformer.py (DEPTHS, ALGO_NAMES); hard-coded so this script does not import torch.
TF_DEPTHS = [2, 5, 10, 20, 50]
TF_ALGOS = ['softmin', 'adam', 'sgd', 'sa', 'langevin']

# ---------------------------------------------------------------------------
# Typography: sizes are absolute, at print scale (figures are saved at their printed width).
# ---------------------------------------------------------------------------
use_paper_style()

FIRA = Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs/MiKTeX/fonts/opentype/public/fira'
_family = 'DejaVu Sans'
if (FIRA / 'FiraSans-Regular.otf').exists():
    for style in ('Regular', 'Italic', 'Medium', 'SemiBold'):
        f = FIRA / f'FiraSans-{style}.otf'
        if f.exists():
            font_manager.fontManager.addfont(str(f))
    _family = 'Fira Sans'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_family, 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': _family,
    'mathtext.it': f'{_family}:italic',
    'mathtext.bf': f'{_family}:bold',
    'font.size': 21,
    'axes.titlesize': 23,
    'axes.titleweight': 'medium',
    'axes.labelsize': 22,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 20,
    'lines.linewidth': 3.0,
    'lines.markersize': 9,
    'axes.linewidth': 1.4,
    'xtick.major.width': 1.4,
    'ytick.major.width': 1.4,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 3,
    'savefig.transparent': False,
})

# Poster geometry (see beamerthemesoftminposter.sty): body 58.4 cm, two columns of 0.485 x body
# = 28.3 cm; a block's inner width is 28.3 - 2 x 0.55 cm padding - rules ~ 27.1 cm. A half-width
# block is (28.3 - 0.8) / 2 = 13.75 cm outside, ~12.55 cm inside.
COL_W = 10.65          # inches: inner width of a full-column block
HALF_W = 4.94          # inches: inner width of a half-column block
# Figure heights (inches), tuned so each poster variant fills its page.
WELLS_ENTRY_H = 10.6   # entry time, double well stacked over quadruple well, variant 1
WELLS_H = 10.2         # 2 x 2 reliability + entry time, variant 2
WELLS_H_FULL = 7.2     # 2 x 2 reliability + cost, variant 3 (more content below it)
HALF_H = 4.4           # half-width figures in variant 3 (LJ, sweep, transformer)
HALF_H_TALL = 5.2      # half-width figures in variants 1-2 (suffix _tall)
CARTOON_H = 5.0        # sign-switch sketch
REDPOT_H = 6.9         # reduced-potential illustration
SOFTMIN = BASELINE_STYLE['softmin'][1]

# Short legend labels for the poster; colours and markers stay those of BASELINE_STYLE so every
# figure matches the paper's.
POSTER_LABEL = {
    'softmin': 'Softmin', 'sa': 'Simulated Annealing', 'langevin': 'Langevin',
    'cbo': 'CBO', 'cbo_annealed': 'CBO annealed', 'pso': 'PSO',
    'standard_cbo': 'Standard CBO', 'standard_pso': 'Standard PSO',
    'adam': 'Adam', 'sgd': 'SGD',
}


def save(fig, name):
    path = OUT / f'{name}.pdf'
    fig.savefig(path, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('wrote', path.relative_to(HERE))


def emphasize_softmin(ax, lw=4.2):
    """Draw Softmin on top and slightly thicker, so it reads first from a distance."""
    for line in ax.get_lines():
        if matplotlib.colors.same_color(line.get_color(), SOFTMIN):
            line.set_zorder(10)
            line.set_linewidth(lw)
    for coll in ax.collections:
        try:
            if matplotlib.colors.same_color(coll.get_edgecolor()[0], SOFTMIN):
                coll.set_zorder(9)
        except (IndexError, ValueError):
            pass


def bump_annotations(ax, size=16):
    """viz.py labels partially reliable points ('86%') at 11 pt; too small at poster scale."""
    for t in ax.texts:
        t.set_fontsize(size)


# ---------------------------------------------------------------------------
# Benchmarks: x-axes, exactly as in the notebook
# ---------------------------------------------------------------------------
DW_P, QW_P = range(1, 31), range(2, 31)
dw_x = []
for delta in DW_P:
    kw = asymmetric_double_well(delta, DOUBLE_WELL_TILT)
    dw_x.append(float(kw['f_vec'](np.array([kw['saddle']])) - kw['f_vec'](np.array([kw['z_start']]))))
qw_x = [unbalanced_quadruple_well_setting(A, -1)['depth_gap'] for A in QW_P]

dw_series = baseline_series(WELL_ALGO_NAMES, '{a}_double_well_{p}.pkl', '{a}_double_well_{p}_status.pkl')
qw_series = baseline_series(WELL_ALGO_NAMES, '{a}_quadruple_well_{p}.pkl', '{a}_quadruple_well_{p}_status.pkl')

well_runs = pd.read_csv('results/master_experiment_log_decay.csv')


def ert_curve(experiment, params, algo):
    """Expected running time (BBOB/COCO): all evaluations over all seeds / number of successes."""
    out = []
    for p in params:
        g = well_runs[(well_runs.experiment == experiment) & (well_runs.parameter == p)]
        ok = int((g[f'{algo}_status'] == 'target_reached').sum())
        cost = g[f'{algo}_oevals'].sum() + g[f'{algo}_gevals'].sum()
        out.append(cost / ok if ok else np.nan)
    return np.asarray(out, dtype=float)


def reliability_panel(ax, xs, series, params, title, xlabel=None):
    plot_reached_fraction_comparison(x=xs, results_dir='results', series=series, params=params,
                                     xlabel=xlabel or '', ylabel='Reached target (%)',
                                     title=title, as_percent=True, ax=ax, show_legend=False)
    ax.set_yticks([0, 50, 100])
    emphasize_softmin(ax)


def entry_panel(ax, xs, series, params, title, xlabel):
    plot_entry_time_comparison(min_reached_frac=0.5, x=xs, results_dir='results', series=series,
                               params=params, xlabel=xlabel, ylabel='Mean entry time',
                               title=title, grid=False, ax=ax, show_legend=False)
    ax.grid(alpha=0.3)
    # viz.py labels partially reliable points ('86%'); at poster scale neighbouring labels collide,
    # so they are dropped here and the reliability is shown in its own panel / stated in the text.
    for t in list(ax.texts):
        t.remove()
    emphasize_softmin(ax)


def cost_panel(ax, experiment, xs, params, title, xlabel):
    for algo in WELL_ALGO_NAMES:
        _, color, marker = BASELINE_STYLE[algo]
        ax.plot(xs, ert_curve(experiment, params, algo), color=color, marker=marker,
                label=POSTER_LABEL[algo])
    ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Evaluations\nper success')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    emphasize_softmin(ax)


DW_XLABEL, QW_XLABEL = 'Barrier height $h$', 'Depth gap'
for series in (dw_series, qw_series):
    for s in series:
        s['label'] = POSTER_LABEL[next(a for a in WELL_ALGO_NAMES if BASELINE_STYLE[a][1] == s['color'])]

# --- shared legend strip for every well / LJ figure (one per poster column) -------------------
fig = plt.figure(figsize=(COL_W, 1.05))
handles = [Line2D([], [], color=BASELINE_STYLE[a][1], marker=BASELINE_STYLE[a][2],
                  lw=4.2 if a == 'softmin' else 3.0, label=POSTER_LABEL[a]) for a in WELL_ALGO_NAMES]
fig.legend(handles=handles, loc='center', ncol=4, frameon=False, columnspacing=1.0,
           handlelength=1.5, handletextpad=0.4, fontsize=19.5)
save(fig, 'legend_baselines')

# --- Variant 1: entry time on both wells (the accepted paper's main figure) -------------------
fig, axes = plt.subplots(2, 1, figsize=(COL_W, WELLS_ENTRY_H))
entry_panel(axes[0], dw_x, dw_series, DW_P, 'Double well', DW_XLABEL)
entry_panel(axes[1], qw_x, qw_series, QW_P, 'Quadruple well', QW_XLABEL)
fig.tight_layout(h_pad=1.2)
save(fig, 'wells_entry')

# --- Variant 2: reliability (top) over entry time (bottom) ------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(COL_W, WELLS_H))
reliability_panel(axes[0][0], dw_x, dw_series, DW_P, 'Double well')
reliability_panel(axes[0][1], qw_x, qw_series, QW_P, 'Quadruple well')
entry_panel(axes[1][0], dw_x, dw_series, DW_P, '', DW_XLABEL)
entry_panel(axes[1][1], qw_x, qw_series, QW_P, '', QW_XLABEL)
for ax in (axes[0][1], axes[1][1]):
    ax.set_ylabel('')
fig.tight_layout(h_pad=1.0, w_pad=1.2)
save(fig, 'wells_reliability_entry')

# --- Variant 3: reliability (top) over cost to solution, failures charged (bottom) ------------
fig, axes = plt.subplots(2, 2, figsize=(COL_W, WELLS_H_FULL))
reliability_panel(axes[0][0], dw_x, dw_series, DW_P, 'Double well')
reliability_panel(axes[0][1], qw_x, qw_series, QW_P, 'Quadruple well')
cost_panel(axes[1][0], 'double_well', dw_x, DW_P, '', DW_XLABEL)
cost_panel(axes[1][1], 'quadruple_well', qw_x, QW_P, '', QW_XLABEL)
for ax in (axes[0][1], axes[1][1]):
    ax.set_ylabel('')
fig.tight_layout(h_pad=1.0, w_pad=1.2)
save(fig, 'wells_reliability_cost')

# Numbers quoted on the poster, printed for checking against the paper.
for name, experiment, params in (('double well', 'double_well', DW_P), ('quadruple well', 'quadruple_well', QW_P)):
    g = well_runs[well_runs.experiment == experiment]
    for algo in WELL_ALGO_NAMES:
        rel = g.groupby('parameter')[f'{algo}_status'].apply(lambda s: (s == 'target_reached').mean() * 100)
        print(f'  {name:15s} {algo:13s} reached %: min {rel.min():5.1f}  max {rel.max():5.1f}')
    for algo in ('softmin', 'sa'):
        ok = int((g[f'{algo}_status'] == 'target_reached').sum())
        cost = g[f'{algo}_oevals'].sum() + g[f'{algo}_gevals'].sum()
        print(f'  {name}: {algo} pooled evaluations per success {cost / ok:.3g}')
    print(f'  {name}: Softmin ERT range {np.nanmin(ert_curve(experiment, params, "softmin")):.3g}'
          f'-{np.nanmax(ert_curve(experiment, params, "softmin")):.3g}')

# ---------------------------------------------------------------------------
# Lennard-Jones quenched energy gap (ported from the lj_energy_gap cell)
# ---------------------------------------------------------------------------
LJ_N = [13, 38, 55, 75]


def lj_figure(width, height, name):
    fig, ax = plt.subplots(figsize=(width, height))
    for algo in LJ_ALGO_NAMES:
        _, color, marker = BASELINE_STYLE[algo]
        means, q1, q3 = [], [], []
        for n in LJ_N:
            with open(f'results/{algo}_e_lennard_jones_n{n}.pkl', 'rb') as f:
                gap = np.asarray(pkl.load(f), dtype=float) - LJ_GLOBAL_MINIMA[n]
            means.append(gap.mean())
            q1.append(np.percentile(gap, 25))
            q3.append(np.percentile(gap, 75))
        means = np.asarray(means)
        err = np.vstack([np.maximum(means - q1, 0), np.maximum(np.asarray(q3) - means, 0)])
        ax.errorbar(LJ_N, means, yerr=err, color=color, marker=marker, capsize=5,
                    label=POSTER_LABEL[algo])
        if name == 'lj_gap_half':
            print(f'  LJ {algo:13s} gap by N {dict(zip(LJ_N, np.round(means, 2)))}')
    ax.set_xlabel('Number of atoms $N$')
    ax.set_ylabel('Gap to best known' if width < 8 else 'Energy gap to best known')
    ax.set_xticks(LJ_N)
    ax.grid(alpha=0.3)
    emphasize_softmin(ax)
    fig.tight_layout()
    save(fig, name)


lj_figure(HALF_W, HALF_H, 'lj_gap_half')
lj_figure(HALF_W, HALF_H_TALL, 'lj_gap_half_tall')

# ---------------------------------------------------------------------------
# Ackley, entry time vs dimension (ported from the ackley_dimensions cell; accepted paper, App.)
# ---------------------------------------------------------------------------
from run_ackley_dimensions import ALGO_NAMES as ACKLEY_ALGO_NAMES, FILENAME_BY_ALGO  # noqa: E402

ACK_D = list(range(10, 100, 10))
_ack_files = {a: t.replace('{dim}', '{p}').removeprefix('results/') for a, t in FILENAME_BY_ALGO.items()}
ack_series = baseline_series(ACKLEY_ALGO_NAMES, _ack_files, '{a}_ackley_function_dim{p}_status.pkl')
for s in ack_series:
    s['label'] = POSTER_LABEL[next(a for a in ACKLEY_ALGO_NAMES if BASELINE_STYLE[a][1] == s['color'])]
for s in ack_series:
    rel = [round(_load_point('results', s, d)[2] * 100) for d in ACK_D]
    print(f'  Ackley {s["label"]:20s} reached % by dim {dict(zip(ACK_D, rel))}')
fig, ax = plt.subplots(figsize=(HALF_W, HALF_H_TALL))
entry_panel(ax, ACK_D, ack_series, ACK_D, '', 'Dimension $d$')
ax.set_xticks([10, 30, 50, 70, 90])
fig.tight_layout()
save(fig, 'ackley_half_tall')   # only variant 1 shows Ackley

# ---------------------------------------------------------------------------
# Ensemble-size sweep (ported from the particle_sweep cell), quadruple well, depth gap 20
# ---------------------------------------------------------------------------
A_MAIN = 20
SWEEP_COLOR = {'softmin': SOFTMIN, 'sa': BASELINE_STYLE['sa'][1]}
AGG = collections.defaultdict(list)
for r in csv.DictReader(open('results/master_particle_sweep.csv')):
    AGG[(int(r['parameter']), int(r['n']))].append(r)


def sweep_panels(algo, A):
    reached, entry, ert = [], [], []
    for n in N_VALUES:
        rs = AGG[(A, n)]
        ok = [r for r in rs if r[f'{algo}_status'] == 'target_reached']
        reached.append(100.0 * len(ok) / len(rs))
        entry.append(np.mean([float(r[algo]) for r in ok]) if ok else np.nan)
        ert.append(sum(float(r[f'{algo}_gevals']) for r in rs) / len(ok) if ok else np.nan)
    return reached, entry, ert


p_fit = 1 - (1 - sweep_panels('sa', A_MAIN)[0][0] / 100.0) ** (1 / N_VALUES[0])
n_dense = np.geomspace(N_VALUES[0], N_VALUES[-1], 200)
print(f'  sweep: SA per-chain p at A={A_MAIN}: {p_fit:.4f}; '
      f'Softmin reached {sweep_panels("softmin", A_MAIN)[0]}; SA reached {sweep_panels("sa", A_MAIN)[0]}')


def sweep_axes(axes, which):
    labels = {'reached': ('Reached target (%)', 'linear'),
              'entry': ('Entry time', 'log'),
              'ert': ('Evaluations per success', 'log')}
    for ax, key in zip(axes, which):
        idx = ('reached', 'entry', 'ert').index(key)
        for algo in ('softmin', 'sa'):
            vals = sweep_panels(algo, A_MAIN)[idx]
            ax.plot(N_VALUES, vals, color=SWEEP_COLOR[algo], marker='o',
                    lw=4.2 if algo == 'softmin' else 3.0, zorder=10 if algo == 'softmin' else 5,
                    label=POSTER_LABEL[algo])
        if key == 'reached':
            ax.plot(n_dense, 100 * (1 - (1 - p_fit) ** n_dense), color='#555555', ls='--', lw=2.4,
                    zorder=1, label='Independent restarts')
            ax.set_ylim(-3, 105)
            ax.set_yticks([0, 50, 100])
        ax.set_xscale('log')
        ax.set_yscale(labels[key][1])
        ax.set_ylabel(labels[key][0])
        ax.set_xlabel('Ensemble size $n$')
        ax.grid(alpha=0.3)


for height, suffix in ((HALF_H, ''), (HALF_H_TALL, '_tall')):
    fig, ax = plt.subplots(figsize=(HALF_W, height))
    sweep_axes([ax], ['reached'])
    ax.legend(loc='lower right', frameon=True, framealpha=0.95, fontsize=17, handlelength=1.5,
              labels=['Softmin', 'Sim. Annealing', 'Independent\nrestarts'])
    fig.tight_layout()
    save(fig, f'sweep_reliability{suffix}')
for algo in ('softmin', 'sa'):
    print(f'  sweep {algo} evaluations per success by n: '
          f'{dict(zip(N_VALUES, [f"{v:.2g}" for v in sweep_panels(algo, A_MAIN)[2]]))}')

# ---------------------------------------------------------------------------
# Transformer depth sweep (ported from the transformer_depth cell)
# ---------------------------------------------------------------------------
tf = pd.read_csv('results/master_transformer.csv')
for a in TF_ALGOS:
    assert (tf[f'{a}_status'] == 'target_reached').all(), f'{a} missed the target on some seed'
fig, ax = plt.subplots(figsize=(HALF_W, HALF_H))
dodge ={a: 1.07 ** (i - (len(TF_ALGOS) - 1) / 2) for i, a in enumerate(TF_ALGOS)}
# Direct labels at the right end instead of a legend (no room for one at half width); the label
# heights are nudged apart where the depth-50 means are close (Langevin 477, Softmin 423, SGD 327).
LABEL_Y = {'softmin': 405, 'adam': 86, 'sgd': 290, 'sa': 1314, 'langevin': 560}
TF_SHORT = {'softmin': 'Softmin', 'adam': 'Adam', 'sgd': 'SGD', 'sa': 'SA', 'langevin': 'Langevin'}
for a in TF_ALGOS:
    _, color, marker = BASELINE_STYLE[a]
    xs = [d * dodge[a] for d in TF_DEPTHS]
    ax.plot(xs, [tf[tf.depth == d][a].mean() for d in TF_DEPTHS], marker=marker, color=color,
            lw=4.2 if a == 'softmin' else 3.0, zorder=10 if a == 'softmin' else 3)
    ax.text(68, LABEL_Y[a], TF_SHORT[a], color=color, fontsize=18, va='center',
            fontweight='medium' if a == 'softmin' else 'normal')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(1.7, 62)
ax.set_xticks(TF_DEPTHS)
ax.set_xticklabels([str(d) for d in TF_DEPTHS])
ax.minorticks_off()
ax.set_xlabel('Depth (layers)')
ax.set_ylabel('Steps to target')
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, 'transformer_half')
print('  transformer mean steps:', {a: [round(tf[tf.depth == d][a].mean()) for d in TF_DEPTHS] for a in TF_ALGOS})

# ---------------------------------------------------------------------------
# Illustration (no data): reduced potential along the one-particle channel, in units of 1/beta
#   beta * u(r) = n (beta r) e^{-beta r} / (n - 1 + e^{-beta r})       (paper, Eq. reduced-potential)
# against the cost r of climbing the same relative energy for one overdamped Langevin particle.
# ---------------------------------------------------------------------------
from scipy.optimize import brentq  # noqa: E402

n = 100
br = np.linspace(-0.4, 5.0, 800)                      # beta * r
bu = n * br * np.exp(-br) / (n - 1 + np.exp(-br))     # beta * u(r)
brc = brentq(lambda t: (n - 1) * (1 - t) + np.exp(-t), 1e-9, 50)   # beta * r_c
buc = n * brc * np.exp(-brc) / (n - 1 + np.exp(-brc))
cap = n / (np.e * (n - 1))
assert buc < cap and 1 < brc < n / (n - 1)
print(f'  reduced potential n={n}: beta*r_c={brc:.4f}, beta*u_c={buc:.4f}, cap={cap:.4f}, '
      f'identity n(r_c-1/beta)={n * (brc - 1):.4f}')

LANG = '#555555'
fig, ax = plt.subplots(figsize=(COL_W, REDPOT_H))
ax.axvspan(brc, br[-1], color='#E69F00', alpha=0.10, lw=0)
ax.plot(br, br, color=LANG, lw=3.0, ls='--', label='Langevin: $r$')
ax.plot(br, bu, color=SOFTMIN, lw=4.4, label='Softmin: $u(r)$')
ax.axhline(cap, color='#BE3C37', lw=2.0, ls=':')
ax.text(1.75, cap + 0.12, r'cap $n/(e(n-1)\beta)$', color='#BE3C37', ha='left',
        va='bottom', fontsize=20)
ax.axvline(brc, color='#333333', lw=1.4, ls='-', alpha=0.5)
ax.text(brc + 0.1, 4.85, r'$r_c$: descend $\to$ climb', fontsize=20, va='top', color='#333333')
h_ex = 4.0
ax.plot([h_ex], [h_ex], 'o', color=LANG, ms=12, zorder=5)
ax.plot([h_ex], [n * h_ex * np.exp(-h_ex) / (n - 1 + np.exp(-h_ex))], 'o', color=SOFTMIN, ms=12, zorder=5)
ax.annotate('', xy=(h_ex, buc + 0.05), xytext=(h_ex, h_ex - 0.12),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=2.2))
ax.text(h_ex + 0.12, 2.3, 'barrier $h$\nvs. $u_h$', fontsize=20, va='center')
ax.set_xlim(br[0], br[-1])
ax.set_ylim(-0.5, 5.0)
ax.set_xlabel(r'relative energy $r$   [$1/\beta$]')
ax.set_ylabel(r'cost  [$1/\beta$]')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=21,
          handlelength=2.2, columnspacing=2.5)
fig.tight_layout()
save(fig, 'reduced_potential')

# ---------------------------------------------------------------------------
# Illustration (no data): sign switch of the effective learning rate on a tilted double well
# ---------------------------------------------------------------------------
f = lambda x: x ** 4 - 2.2 * x ** 2 - 0.45 * x   # shallow well at x~-1.0, deeper well at x~1.1
CLIMB = '#C27C00'
fig, ax = plt.subplots(figsize=(COL_W, CARTOON_H))
xs = np.linspace(-1.6, 1.63, 600)
ax.plot(xs, f(xs), color='#222222', lw=3.2, zorder=2)
level = -0.45
ax.axhline(level, color='#BE3C37', lw=2.2, ls='--', zorder=1)
ax.text(2.75, level - 0.07, 'switching level\n' r'$J_\beta+1/\beta$', color='#BE3C37', fontsize=19,
        va='top', ha='right', multialignment='right')


def particle(x0, color, dx=0.0):
    y0 = f(x0)
    ax.plot([x0], [y0], 'o', ms=18, color=color, mec='white', mew=2.0, zorder=6)
    if dx:
        ax.annotate('', xy=(x0 + dx, f(x0 + dx)), xytext=(x0, y0), zorder=7,
                    arrowprops=dict(arrowstyle='-|>,head_width=0.45,head_length=0.8', color=color,
                                    lw=3.4, shrinkA=12, shrinkB=0))


particle(-1.0, SOFTMIN)
particle(-1.2, SOFTMIN, 0.15)   # f(-1.2) = -0.56, below the switching level, so it descends
particle(-0.74, SOFTMIN, -0.16)
particle(-0.42, CLIMB, 0.24)
ax.annotate('', xy=(0.8, f(0.8) + 0.22), xytext=(-0.02, 0.12), zorder=3,
            arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.7', color='#777777',
                            lw=2.2, ls=(0, (2, 2)), connectionstyle='arc3,rad=-0.35'))
ax.text(0.62, 0.08, 'noise', fontsize=20, color='#555555', va='bottom')
ax.text(-1.0, -1.12, r'$A_k>0$: descend', color=SOFTMIN, fontsize=22, ha='center', va='top')
ax.text(-0.42, 0.22, r'$A_k<0$: climb', color=CLIMB, fontsize=22, ha='center', va='bottom')
ax.set_xlim(-1.6, 2.75)
ax.set_ylim(-1.85, 1.0)
ax.axis('off')
fig.tight_layout()
save(fig, 'sign_switch_cartoon')
