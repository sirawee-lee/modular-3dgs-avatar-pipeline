"""Plot per-frame HUGS render timing (hugs_logs/frame_timing.csv) in the ImmerEdge25 style."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

color_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                 '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
plt.rcParams.update({
    'font.family': 'Liberation Serif', 'font.size': 23, 'axes.titlesize': 23,
    'axes.labelsize': 23, 'xtick.labelsize': 18, 'ytick.labelsize': 18,
    'legend.fontsize': 16, 'text.usetex': False, 'ps.fonttype': 42,
})
figsize = (9, 6)


def style(ax):
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save(fig, out, name):
    fig.tight_layout()
    for ext in ('png', 'eps'):
        fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='output_text2hugs')
    ap.add_argument('--run', default=None, help='run dir name for per-frame plot (default: latest)')
    ap.add_argument('--out', default='figs/frame_timing')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.root).glob('*/hugs_logs/frame_timing.csv'))
    run = Path(a.root) / a.run / 'hugs_logs/frame_timing.csv' if a.run else files[-1]

    # (1) per-frame stacked compute + write for one run
    d = pd.read_csv(run)
    fig, ax = plt.subplots(figsize=figsize)
    ms = lambda c: d[c] * 1000
    ax.bar(d.frame_num, ms('compute_s'), width=1.0, color=color_palette[0], label='Compute')
    ax.bar(d.frame_num, ms('write_s'), width=1.0, bottom=ms('compute_s'), color=color_palette[1], label='Write')
    ax.axhline(1000 / 30, color=color_palette[3], ls='--', lw=2, label='30 FPS budget')
    ax.set_xlabel('Frame index'); ax.set_ylabel('Per-frame time (ms)')
    ax.set_ylim(0, 90); ax.legend(loc='upper right', framealpha=0.9); style(ax)
    save(fig, out, 'frame_timing_per_frame')

    # (2) CDF of frame wall time across runs
    fig, ax = plt.subplots(figsize=figsize)
    markers = ['o', 's', '^', 'D', 'P', 'X', 'v', '*']
    for i, f in enumerate(files):
        v = np.sort(pd.read_csv(f).frame_wall_s.values * 1000)
        y = np.arange(1, len(v) + 1) / len(v) * 100
        c = color_palette[i % 10]
        ax.step(v, y, where='post', color=c, lw=2)
        ax.plot(v[::10], y[::10], ls='none', marker=markers[i % 8], color=c, ms=8,
                label=f.parts[-3][:15], zorder=3)
    ax.set_xlabel('Frame time (ms)'); ax.set_ylabel('CDF (%)')
    ax.set_ylim(0, 108); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.grid(True, linestyle='--', alpha=0.4); ax.legend(loc='lower right', framealpha=0.9, fontsize=11)
    style(ax)
    save(fig, out, 'frame_timing_cdf')

    # (3) mean per-run breakdown
    rows = [(f.parts[-3][:15], *pd.read_csv(f)[['compute_s', 'write_s']].mean().values * 1000) for f in files]
    t = pd.DataFrame(rows, columns=['run', 'compute', 'write'])
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(t))
    ax.bar(x, t.compute, color=color_palette[0], label='Compute')
    ax.bar(x, t.write, bottom=t.compute, color=color_palette[1], label='Write')
    ax.set_xticks(x); ax.set_xticklabels([f'R{i+1}' for i in x])
    ax.set_xlabel('Run'); ax.set_ylabel('Mean frame time (ms)')
    ax.legend(loc='upper left', framealpha=0.9); style(ax)
    save(fig, out, 'frame_timing_breakdown')
    print(t.to_string()); print('saved to', out)


if __name__ == '__main__':
    main()
