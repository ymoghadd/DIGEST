"""Export validation comparison and selected-model confusion plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    summary = json.loads((root / 'summary.json').read_text())
    records = summary['ranking']
    labels = [r['configuration'].replace('no_history_no_recurrence', 'No history/recur').replace('_', ' ') for r in records]
    y = np.arange(len(records))
    fig, ax = plt.subplots(figsize=(11, 5.5), layout='constrained')
    for seed, marker in enumerate(('o', 's', '^')):
        ax.scatter([100*r['split_accuracies'][seed] for r in records], y + (seed-1)*0.12,
                   marker=marker, s=45, label=f'Split {seed}', alpha=.8)
    ax.scatter([100*r['accuracy'] for r in records], y, marker='D', color='black', s=30, label='Pooled')
    ax.axvline(80, color='gray', linestyle='--', label='80% target')
    ax.set_yticks(y, labels); ax.invert_yaxis()
    ax.set_xlabel('Validation exact-match accuracy (%) — expected-outcome labels')
    ax.set_title('Seven configurations, identical validation splits; test patients reserved')
    ax.grid(axis='x', alpha=.2); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=5, fontsize=8)
    fig.savefig(root / 'validation_accuracy.png', dpi=180)
    fig.savefig(root / 'validation_accuracy.pdf')
    plt.close(fig)
    confusion = np.zeros((6, 6), dtype=int)
    for seed in (0, 1, 2):
        result = json.loads((root/'best_models'/f'seed_{seed}'/'validation_results.json').read_text())
        for row in result['rows']:
            confusion[int(row['oracle_optimal_food_id'].rsplit('_',1)[1]), int(row['model_food_id'].rsplit('_',1)[1])] += 1
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    ax.imshow(confusion, cmap='Blues')
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(confusion[i,j]), ha='center', va='center', color='white' if confusion[i,j] > confusion.max()/2 else 'black')
    ax.set_xticks(range(6), [f'Food {i}' for i in range(6)])
    ax.set_yticks(range(6), [f'Food {i}' for i in range(6)])
    ax.set_xlabel('Predicted food'); ax.set_ylabel('Expected-outcome ground truth')
    ax.set_title('Selected configuration: validation confusion counts\nRepeated validation patients across splits')
    fig.savefig(root/'best_model_confusion.png',dpi=180)
    plt.close(fig)
    np.savetxt(root/'best_model_confusion.csv', confusion, delimiter=',', fmt='%d', header='predicted_food_0,predicted_food_1,predicted_food_2,predicted_food_3,predicted_food_4,predicted_food_5', comments='')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
