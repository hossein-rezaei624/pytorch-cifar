"""
Figure 4 for the CGR TMLR major-revision resubmission (Section 5.2).

CGR vs. CSReL-CL-Prv paired-difference bar chart. Four panels (CIL-ACC,
CIL-BWT, TIL-ACC, TIL-BWT), 9 bars per panel (3 datasets × 3 buffer sizes).
Each bar's height is the mean paired difference (CGR − CSReL-CL-Prv) across
the 5 matched seeds; the error bar is the standard deviation of those 5
paired differences. A '*' above (or below) a bar marks cells where a
two-sided paired t-test gives p < 0.05, favouring CGR (above zero) or
CSReL-CL-Prv (below zero).

Data source: per-seed ACC and BWT values for CGR and CSReL-CL-Prv on all 9
(dataset, buffer) cells for both CIL and TIL evaluations, loaded from the
Excel workbook supplied by the author.

Usage:
    python cgr_figure_4.py
        reads from the default input path (override via CGR_INPUT_XLSX)
        and writes figure_4_cgr_vs_csrel.pdf (and a .png preview) to the
        current working directory (override via CGR_FIG_OUT).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats


# ---------------------------------------------------------------------------
# Constants: 9-cell ordering, dataset labels, colors.
# ---------------------------------------------------------------------------

DATASET_NAMES = {
    'seq-cifar100': 'Split CIFAR-100',
    'seq-miniimg':  'Split Mini-ImageNet',
    'seq-tinyimg':  'Split Tiny-ImageNet',
}
DATASET_ORDER = ['seq-cifar100', 'seq-miniimg', 'seq-tinyimg']
BUFFERS = [500, 1000, 2000]
# Flat 9-cell order: [C500, C1000, C2000, M500, M1000, M2000, T500, T1000, T2000]
CELL_KEYS = [(d, b) for d in DATASET_ORDER for b in BUFFERS]
N_CELLS = len(CELL_KEYS)
ALPHA = 0.05

DATASET_COLORS = {
    'seq-cifar100': '#1F77B4',
    'seq-miniimg':  '#2CA02C',
    'seq-tinyimg':  'darkorange',
}

# Column indices in the author's xlsx (0-indexed). See the workbook layout:
#   cols 0..7   = CGR block (Method, dataset, Buffer, Seed, ACC_cil, BWT_cil, ACC_til, BWT_til)
#   col 8       = blank
#   cols 9..16  = CSReL-CL-Prv block (same structure)
COL = {
    'cgr_method':   0,  'cgr_dataset':  1,  'cgr_buffer': 2,  'cgr_seed': 3,
    'cgr_acc_cil':  4,  'cgr_bwt_cil':  5,  'cgr_acc_til': 6, 'cgr_bwt_til': 7,
    'csr_method':   9,  'csr_dataset': 10,  'csr_buffer': 11, 'csr_seed': 12,
    'csr_acc_cil': 13,  'csr_bwt_cil': 14,  'csr_acc_til': 15, 'csr_bwt_til': 16,
}


# ---------------------------------------------------------------------------
# Data loading.
# ---------------------------------------------------------------------------

def load_per_seed(xlsx_path: str | Path) -> dict:
    """Load per-seed CGR and CSReL-CL-Prv values.

    Returns a dict keyed by (dataset, buffer, metric), where metric is one of
    'cil_acc', 'cil_bwt', 'til_acc', 'til_bwt'. Each value is a tuple
    (cgr_values, csr_values), both length-5 numpy arrays with matched seeds.
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb['Sheet1']

    rows_by_cell: dict[tuple, list] = {}
    for row in ws.iter_rows(values_only=True):
        if row[COL['cgr_method']] != 'CGR':
            continue
        if row[COL['csr_method']] != 'CSReL-CL-Prv':
            continue
        cgr_dataset = row[COL['cgr_dataset']]
        csr_dataset = row[COL['csr_dataset']]
        buf = row[COL['cgr_buffer']]
        seed = row[COL['cgr_seed']]
        assert row[COL['csr_buffer']] == buf and row[COL['csr_seed']] == seed, \
            f'Buffer/seed mismatch in row (cgr={buf,seed}, csr={row[COL["csr_buffer"]],row[COL["csr_seed"]]})'
        key = (cgr_dataset, buf)
        rows_by_cell.setdefault(key, []).append({
            'seed': seed,
            'cgr_acc_cil': float(row[COL['cgr_acc_cil']]),
            'cgr_bwt_cil': float(row[COL['cgr_bwt_cil']]),
            'cgr_acc_til': float(row[COL['cgr_acc_til']]),
            'cgr_bwt_til': float(row[COL['cgr_bwt_til']]),
            'csr_acc_cil': float(row[COL['csr_acc_cil']]),
            'csr_bwt_cil': float(row[COL['csr_bwt_cil']]),
            'csr_acc_til': float(row[COL['csr_acc_til']]),
            'csr_bwt_til': float(row[COL['csr_bwt_til']]),
        })

    data: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    expected_ds = {d: {b: 0 for b in BUFFERS} for d in DATASET_ORDER}
    # Translate CSReL's dataset names onto the CGR convention. The workbook
    # uses 'tiny_imagenet' and 'mini_imagenet' in the CSReL columns but
    # 'seq-tinyimg' / 'seq-miniimg' / 'seq-cifar100' in the CGR columns; the
    # CGR key is the one we carry forward.
    for (ds, buf), seed_rows in rows_by_cell.items():
        assert ds in DATASET_NAMES, f'Unknown dataset {ds!r}'
        # Sort by seed index so paired alignment is explicit.
        seed_rows.sort(key=lambda r: r['seed'])
        seeds = [r['seed'] for r in seed_rows]
        assert seeds == sorted(seeds), 'Seed sort failed'
        expected_ds[ds][buf] = len(seed_rows)
        for metric_key, cgr_col, csr_col in [
            ('cil_acc', 'cgr_acc_cil', 'csr_acc_cil'),
            ('cil_bwt', 'cgr_bwt_cil', 'csr_bwt_cil'),
            ('til_acc', 'cgr_acc_til', 'csr_acc_til'),
            ('til_bwt', 'cgr_bwt_til', 'csr_bwt_til'),
        ]:
            cgr = np.array([r[cgr_col] for r in seed_rows], dtype=float)
            csr = np.array([r[csr_col] for r in seed_rows], dtype=float)
            data[(ds, buf, metric_key)] = (cgr, csr)

    # Sanity: every expected cell has 5 seeds.
    missing = [(d, b, n) for d, buf_counts in expected_ds.items()
               for b, n in buf_counts.items() if n != 5]
    if missing:
        raise RuntimeError(f'Expected 5 seeds per cell; incomplete: {missing}')

    return data


def paired_stats(data: dict, metric: str) -> dict:
    """Compute paired-difference mean/std and paired two-sided t-test p-values.

    Returns a dict with three length-9 numpy arrays, keyed 'diff_mean',
    'diff_std', 'p_value', in the order defined by CELL_KEYS.
    """
    diff_mean = np.zeros(N_CELLS)
    diff_std = np.zeros(N_CELLS)
    p_value = np.zeros(N_CELLS)
    for i, (ds, buf) in enumerate(CELL_KEYS):
        cgr, csr = data[(ds, buf, metric)]
        diffs = cgr - csr
        diff_mean[i] = diffs.mean()
        # Use ddof=1 for the sample standard deviation (matches scipy.ttest_rel internals).
        diff_std[i] = diffs.std(ddof=1)
        t_result = stats.ttest_rel(cgr, csr)
        p_value[i] = t_result.pvalue
    return {'diff_mean': diff_mean, 'diff_std': diff_std, 'p_value': p_value}


# ---------------------------------------------------------------------------
# Figure 4 — four-panel paired-difference bar chart.
# ---------------------------------------------------------------------------

_CELL_X_POSITIONS = np.arange(N_CELLS) + np.concatenate(
    [np.zeros(3), np.ones(3), 2 * np.ones(3)]
) * 0.7
_CELL_DATASET_KEYS = [ds for ds in DATASET_ORDER for _ in BUFFERS]
_CELL_BUFFER_LABELS = [str(b) for _ in DATASET_ORDER for b in BUFFERS]


def _bar_panel(ax, stats_dict: dict, title: str, ylabel: str, show_xlabels: bool, ylim) -> None:
    diff_mean = stats_dict['diff_mean']
    diff_std = stats_dict['diff_std']
    p_value = stats_dict['p_value']

    colors = [DATASET_COLORS[ds] for ds in _CELL_DATASET_KEYS]
    bars = ax.bar(_CELL_X_POSITIONS, diff_mean, yerr=diff_std,
                  color=colors, edgecolor='black', linewidth=0.6,
                  capsize=4, width=0.90,
                  error_kw={'elinewidth': 1.2, 'capthick': 1.2, 'ecolor': '#444444'})
    ax.axhline(0, color='black', linewidth=1.0)
    ax.set_ylim(*ylim)
    ax.set_xticks(_CELL_X_POSITIONS)
    if show_xlabels:
        ax.set_xticklabels(_CELL_BUFFER_LABELS, fontsize=13, rotation=90, ha='center', va='top')
        ax.set_xlabel('Buffer size', fontsize=16, labelpad=7)
    else:
        ax.set_xticklabels([])
    ax.set_ylabel(ylabel, fontsize=16)
    #ax.set_title(title, fontsize=18, fontweight='bold')
    ax.text(0.5, -0.30, title, transform=ax.transAxes, ha='center', va='top', fontsize=17, fontweight='bold')
    ##ylim = ax.get_ylim()
    ##yticks = ax.get_yticks()
    ax.tick_params(axis='y', labelsize=13)
    ax.tick_params(axis='both', length=6, width=1.2)
    ax.set_yticks(np.arange(-4, 13, 4))
    ##ax.set_ylim(ylim)
    ##ax.set_yticks(yticks)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    y0, y1 = ax.get_ylim()
    y_range = y1 - y0
    for i, bar in enumerate(bars):
        if p_value[i] >= ALPHA:
            continue
        y = bar.get_height()
        err = diff_std[i]
        if y >= 0:
            offset = err + y_range * 0.02
            va = 'bottom'
        else:
            offset = -(err + y_range * 0.02)
            va = 'top'
        ax.text(bar.get_x() + bar.get_width() / 2, y + offset, '*',
                ha='center', va=va, fontsize=19, fontweight='bold', color='black')


def figure_4(data: dict, out_path: str | Path, dpi: int = 600) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(20.0, 4.5), sharex=False)
    fig.subplots_adjust(hspace=0.0, wspace=0.22,
                        left=0.05, right=0.99, top=1.10, bottom=0.30)

    panel_specs = [
        ('(a) CIL — ACC', 'ACC(CGR) − ACC(CSReL-CL-Prv)', 'cil_acc', axes[0], True, (-5, 12)),
        ('(b) CIL — BWT', 'BWT(CGR) − BWT(CSReL-CL-Prv)', 'cil_bwt', axes[1], True, (-5, 12)),
        ('(c) TIL — ACC', 'ACC(CGR) − ACC(CSReL-CL-Prv)', 'til_acc', axes[2], True, (-5, 12)),
        ('(d) TIL — BWT', 'BWT(CGR) − BWT(CSReL-CL-Prv)', 'til_bwt', axes[3], True, (-5, 12)),
    ]
    for title, ylabel, metric, ax, show_xlabels, ylim in panel_specs:
        stats_dict = paired_stats(data, metric)
        _bar_panel(ax, stats_dict, title, ylabel, show_xlabels, ylim)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=DATASET_COLORS[ds],
                      edgecolor='black', linewidth=0.6)
        for ds in DATASET_ORDER
    ] + [Line2D([0], [0], marker='$*$', color='black', linestyle='',
                markersize=10)]
    legend_labels = [DATASET_NAMES[ds] for ds in DATASET_ORDER] + \
                    ['p < 0.05 (paired two-sided t-test)']
    fig.legend(legend_handles, legend_labels, loc='upper center',
               ncol=4, frameon=False, fontsize=16,
               bbox_to_anchor=(0.5, 1.235))

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Convenience: print the computed per-cell table so the author can verify
# against the significance asterisks in the published Tables 2 and 3.
# ---------------------------------------------------------------------------

def print_summary(data: dict) -> None:
    for metric, label in [('cil_acc', 'CIL ACC'),
                          ('cil_bwt', 'CIL BWT'),
                          ('til_acc', 'TIL ACC'),
                          ('til_bwt', 'TIL BWT')]:
        s = paired_stats(data, metric)
        print(f'\n=== {label} (CGR − CSReL-CL-Prv) ===')
        print(f'  {"cell":<28} {"mean":>8} {"std":>7} {"p-value":>10} {"sig":>5}')
        for i, (ds, buf) in enumerate(CELL_KEYS):
            tag = '*' if s['p_value'][i] < ALPHA else ' '
            direction = '+' if s['diff_mean'][i] > 0 else '−'
            print(f'  {DATASET_NAMES[ds]+" b="+str(buf):<28} '
                  f'{s["diff_mean"][i]:>+8.3f} {s["diff_std"][i]:>7.3f} '
                  f'{s["p_value"][i]:>10.4g} {tag+direction:>5}')


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

DEFAULT_XLSX = '/content/t_test_.xlsx'


def main() -> None:
    xlsx_path = Path(os.environ.get('CGR_INPUT_XLSX', DEFAULT_XLSX))
    out_dir = Path(os.environ.get('CGR_FIG_OUT', '.'))
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_per_seed(xlsx_path)
    print_summary(data)

    pdf = figure_4(data, out_dir / 'figure_4_cgr_vs_csrel.pdf')
    png = figure_4(data, out_dir / 'figure_4_cgr_vs_csrel.png', dpi=600)
    print(f'\nWrote: {pdf}')
    print(f'Wrote: {png}')


if __name__ == '__main__':
    main()
