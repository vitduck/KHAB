#!/usr/bin/env python3
"""Plot a power trace (<output>.power.csv) into <output>.power.png.

One panel per superchip i: gpu<i> and cpu<i> stacked as filled areas, so the
top edge is the module total, with its rolling mean in red. A node_W column
(cray) gets its own panel on top. The x axis is the progress of the run in %.

    python plot.py <output>.power.csv [...]
"""
from __future__ import annotations

import csv
import math
import os
import re
import sys

# rolling mean over this fraction of the samples, at least _WINDOW_MIN samples;
# left out when the trace is shorter than 4 windows
_WINDOW_FRAC = 0.02
_WINDOW_MIN = 5


def read_trace(path: str) -> dict[str, list[float]]:
    """{'t_s': [...], 'gpu0_W': [...], ...}; NA becomes nan."""
    with open(path) as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return {}
    cols = rows[0]
    data = {c: [] for c in cols}
    for row in rows[1:]:
        if len(row) != len(cols):
            continue
        for c, v in zip(cols, row):
            data[c].append(math.nan if v == 'NA' else float(v))
    return data


def rolling_mean(values: list[float], window: int) -> list[float]:
    """Centred moving average; nan samples are left out of each window."""
    half = window // 2
    out = []
    for k in range(len(values)):
        win = [v for v in values[max(0, k - half):k + half + 1] if not math.isnan(v)]
        out.append(sum(win) / len(win) if win else math.nan)
    return out


def plot_power(path: str, png: str | None = None, title: str | None = None) -> str | None:
    """Write the plot of one trace; returns the png path, None without matplotlib or samples."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    data = read_trace(path)
    if not data or len(data['t_s']) < 2:
        return None
    if png is None:
        png = re.sub(r'\.csv$', '', path) + '.png'
    if title is None:
        title = re.sub(r'\.power\.csv$', '', os.path.basename(path))

    t = data['t_s']
    x = [100 * v / t[-1] for v in t]
    window = max(_WINDOW_MIN, round(_WINDOW_FRAC * len(t)))

    # one panel per superchip, node total first when present
    chips = sorted(int(m.group(1)) for c in data if (m := re.fullmatch(r'gpu(\d+)_W', c)))
    panels = []
    if 'node_W' in data:
        panels.append(('node', [('node', data['node_W'])]))
    for i in chips:
        parts = [(f'gpu{i}', data[f'gpu{i}_W'])]
        if f'cpu{i}_W' in data:
            parts.append((f'cpu{i}', data[f'cpu{i}_W']))
        panels.append((f'superchip {i}', parts))
    if not panels:
        return None

    totals = []
    for _, parts in panels:
        totals.append([sum(vals) for vals in zip(*(p[1] for p in parts))])
    top = max((v for tot in totals for v in tot if not math.isnan(v)), default=100)
    # headroom for the legend
    ymax = 100 * math.ceil(top * 1.3 / 100)

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels)), sharex=True, squeeze=False)
    colors = ['green', 'yellowgreen']
    for ax, (label, parts), total in zip(axes[:, 0], panels, totals):
        ys = [[0.0 if math.isnan(v) else v for v in p[1]] for p in parts]
        ax.stackplot(x, ys, labels=[f'{p[0]} (W)' for p in parts], colors=colors[:len(parts)], alpha=0.65)
        if len(t) >= 4 * window:
            ax.plot(x, rolling_mean(total, window), color='red', label='Average')
        ax.text(0.01, 0.95, label, transform=ax.transAxes, va='top', fontweight='bold')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, ymax)
        ax.set_ylabel('Power Draw (W)')
        ax.grid(True, linestyle=':')
        ax.legend(loc='upper right', ncol=3, fontsize='small')
    axes[-1, 0].set_xlabel('Progress (%)')
    fig.suptitle(title, fontsize='medium')
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('usage: plot.py <output>.power.csv [...]')
        sys.exit(1)
    for arg in sys.argv[1:]:
        out = plot_power(arg)
        print(out if out else f'{arg}: no plot (matplotlib missing or no samples)')
