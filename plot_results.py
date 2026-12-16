"""Regenerate report plots from included CSV/JSON data; no GPU required."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
rows = json.loads((ROOT / 'results/summary.json').read_text(encoding='utf-8'))
labels = ['baseline', '500 iterations', 'box_target=40', 'qpos=30', 'box_target=4']
colors = ['#2477b3', '#dc7251', '#378e70', '#a55a96', '#d2a535']
plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].bar(labels, [r['mean_reward'] for r in rows], color=colors)
axes[0].set(ylabel='Training mean_reward', title='Reward definitions differ across reward experiments')
axes[1].bar(labels, [r['successes'] for r in rows], color=colors)
axes[1].set(ylabel='Successful evaluation episodes / 10', ylim=(0, 11), title='Same success criterion and evaluation seeds')
axes[1].set_yticks(range(0, 11, 2))
for axis in axes:
    axis.tick_params(axis='x', labelrotation=25)
    axis.grid(axis='y', alpha=.2)
    axis.set_axisbelow(True)
fig.tight_layout()
for suffix in ['png', 'svg']:
    fig.savefig(ROOT / f'figures/experiment_comparison.{suffix}', dpi=180)
plt.close(fig)
with (ROOT / 'results/baseline_curve.csv').open() as stream:
    curve = list(csv.DictReader(stream))
fig, axis = plt.subplots(figsize=(9, 4.5))
axis.plot([int(r['iteration']) for r in curve], [float(r['mean_reward']) for r in curve], linewidth=1, color=colors[0])
axis.axvline(100, linestyle='--', color='gray', linewidth=1, label='Resume from checkpoint 100')
axis.set(xlabel='Iteration', ylabel='Training mean_reward', title='Baseline: preserved training logs')
axis.grid(alpha=.2)
axis.legend()
fig.tight_layout()
for suffix in ['png', 'svg']:
    fig.savefig(ROOT / f'figures/baseline_curve.{suffix}', dpi=180)
plt.close(fig)
print('Figures regenerated from included data.')

# Additional full curves imported from the original Drive; scale_half is absent.
import re
fig, axis = plt.subplots(figsize=(10, 5))
for name in ['baseline', 'box_target_strong', 'qpos_strong', 'box_target_4']:
    folder = ROOT / 'evidence/source_drive/logs' / name
    points = {}
    for path in sorted(folder.glob('training*.txt'), key=lambda p: 'resume' in p.name):
        text = re.sub(r'\x1b\[[0-9;]*m', '', path.read_text(errors='replace'))
        for match in re.finditer(r'Learning iteration (\d+)/\d+.*?Mean reward:\s*([-+\d.eE]+)', text, re.S):
            step, value = int(match[1]), float(match[2])
            if name == 'baseline' and 'resume' not in path.name and step >= 100:
                continue
            points[step] = value
    if points:
        steps = sorted(points)
        axis.plot(steps, [points[s] for s in steps], label=name, linewidth=.8, alpha=.85)
if axis.lines:
    axis.set(xlabel='Iteration', ylabel='Training mean_reward', title='Available training curves: reward definitions differ')
    axis.grid(alpha=.2)
    axis.legend()
    fig.tight_layout()
    for suffix in ['png', 'svg']:
        fig.savefig(ROOT / f'figures/available_training_curves.{suffix}', dpi=180)
plt.close(fig)
