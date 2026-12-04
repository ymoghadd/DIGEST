#!/usr/bin/env python3
"""Add the saved Pruned GBDT results to the v5 ablation comparison figures.

No model is fitted and no oracle is reopened: the script joins the already
scored ablation and pruned-component reports after checking cohort/test IDs.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5'
ABL=BASE/'gbdt_ablations'
PRUNED=BASE/'gbdt_pruned_components_comparison'
ABL_KEYS=('full_selected2d','no_ekf','online_ridge','no_food_state','linear_food','no_exposure_memory','no_fodmap','no_baseline_drivers')
ORDER=('full_selected2d','pruned_digest','no_ekf','online_ridge','no_food_state','linear_food','no_exposure_memory','no_fodmap','no_baseline_drivers')
LABELS={
 'full_selected2d':'Full Selected 2D (historical)',
 'pruned_digest':'Pruned GBDT (online ridge)',
 'no_ekf':'No EKF / personalization',
 'online_ridge':'Online ridge instead of EKF',
 'no_food_state':'No food × state interactions',
 'linear_food':'Linear food-response features only',
 'no_exposure_memory':'No exposure memory',
 'no_fodmap':'No FODMAP features',
 'no_baseline_drivers':'No baseline drivers',
}
COLORS={'full_selected2d':'#4c78a8','pruned_digest':'#2a9d8f','no_ekf':'#f58518','online_ridge':'#e45756','no_food_state':'#72b7b2','linear_food':'#54a24b','no_exposure_memory':'#b279a2','no_fodmap':'#9d755d','no_baseline_drivers':'#ff9da6'}
METRICS=(('top1_agreement','Top-1 agreement (%)',True),('top3_inclusion','Top-3 inclusion (%)',True),('top5_inclusion','Top-5 shortlist inclusion (%)',True),('top1_regret','Top-1 regret',False),('factual_mse','Factual MSE',False))
PRUNED_MAP={'top1_agreement':'top1','top3_inclusion':'top3','top5_inclusion':'top5','top1_regret':'regret','factual_mse':'factual_mse'}

def main():
    report=json.loads((ABL/'report.json').read_text())
    pr=json.loads((PRUNED/'report.json').read_text())
    af=json.loads((ABL/'frozen_selection.json').read_text())['cohorts']
    pf=json.loads((PRUNED/'frozen_selection.json').read_text())['cohorts']
    cohorts=set(af)
    if cohorts!=set(pf) or len(cohorts)!=45:
        raise RuntimeError('Ablation and Pruned GBDT cohort sets do not match.')
    for cohort in sorted(cohorts):
        if af[cohort]['test_patient_ids']!=pf[cohort]['test_patient_ids']:
            raise RuntimeError(f'Test patient split mismatch: {cohort}')
    absolute={}
    source_key = 'digest_pruned' if 'digest_pruned' in pr['absolute_metrics_seed_cluster_bootstrap'] else 'gbdt_pruned'
    source=pr['absolute_metrics_seed_cluster_bootstrap'][source_key]
    absolute['pruned_digest']={m:{'estimate':source[PRUNED_MAP[m]]['mean'],'ci95':source[PRUNED_MAP[m]]['ci95']} for m,_,_ in METRICS}
    for model_key in ABL_KEYS:
        absolute[model_key]=report['aggregate'][model_key]
    # Paired cluster differences: Pruned GBDT minus each existing ablation.
    seed_abl={r['model']:{int(r['seed']):r for r in report['per_seed_cluster'] if r['model']==r['model']} for r in []}
    seed_abl={k:{int(r['seed']):r for r in report['per_seed_cluster'] if r['model']==k} for k in ABL_KEYS}
    seed_pr={int(seed):vals[source_key] for seed,vals in pr['per_seed_cluster_metrics'].items()}
    seeds=sorted(seed_pr)
    paired={}
    rng=np.random.default_rng(20261028)
    for other in ABL_KEYS:
        if other=='full_selected2d': continue
        paired[other]={}
        for metric,_,_ in METRICS:
            src=PRUNED_MAP[metric]
            delta=np.asarray([seed_pr[s][src]-seed_abl[other][s][metric] for s in seeds])
            draws=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(axis=1)
            paired[other][metric]={'estimate':float(delta.mean()),'ci95':[float(x) for x in np.quantile(draws,[.025,.975])],'per_seed_differences':delta.tolist()}
    # Paired Pruned GBDT minus historical full Selected 2D.
    p_vs_full=pr['paired_differences_pruned_minus_saved_model_seed_cluster_bootstrap']['selected2d']
    paired['full_selected2d']={m:{'estimate':p_vs_full[PRUNED_MAP[m]]['mean'],'ci95':p_vs_full[PRUNED_MAP[m]]['ci95'],'per_seed_differences':[
        seed_pr[s][PRUNED_MAP[m]]-seed_abl['full_selected2d'][s][m] for s in seeds]} for m,_,_ in METRICS}
    details={'status':'Post-selection development comparison on the same 45 examined cohorts; not independent confirmation.','cohorts':45,'seed_clusters':seeds,'split_check':'Pruned GBDT and ablation test patient IDs match for every cohort.','selection':'Pruned GBDT population ridge and online-ridge penalties selected by factual validation probability MSE; its architecture was selected after oracle-scored ablations on these same cohorts.','absolute_seed_cluster_summary':absolute,'paired_pruned_minus_ablation':paired}
    (ABL/'pruned_digest_reference.json').write_text(json.dumps(details,indent=2)+'\n')
    # Absolute metric levels with seed-cluster intervals.
    fig,axes=plt.subplots(1,5,figsize=(24,5.7))
    for ax,(metric,title,percent) in zip(axes,METRICS):
        scale=100 if percent else 1
        vals=np.array([absolute[k][metric]['estimate']*scale for k in ORDER])
        lo=np.array([(absolute[k][metric]['estimate']-absolute[k][metric]['ci95'][0])*scale for k in ORDER])
        hi=np.array([(absolute[k][metric]['ci95'][1]-absolute[k][metric]['estimate'])*scale for k in ORDER])
        bars=ax.bar(range(len(ORDER)),vals,color=[COLORS[k] for k in ORDER],yerr=np.array([lo,hi]),capsize=3)
        ax.set_title(title);ax.set_xticks(range(len(ORDER)));ax.set_xticklabels([LABELS[k] for k in ORDER],rotation=68,ha='right',fontsize=7);ax.grid(axis='y',alpha=.25)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{val:.1f}' if percent else f'{val:.4f}',ha='center',va='bottom',fontsize=6.5)
    fig.suptitle('Pruned GBDT and v5 development ablations (same examined cohorts)')
    fig.tight_layout();fig.savefig(ABL/'ablation_metrics.png',dpi=180);fig.savefig(ABL/'ablation_metrics.svg');plt.close(fig)
    # Split the overview into ranking and factual-prediction panels for papers.
    for stem, metric_group, figsize in (
        ('ablation_ranking_metrics', METRICS[:3], (18, 6.2)),
        ('ablation_prediction_error_metrics', METRICS[3:], (12, 6.2)),
    ):
        fig, axes = plt.subplots(1, len(metric_group), figsize=figsize)
        if len(metric_group) == 1:
            axes = [axes]
        for ax, (metric, title, percent) in zip(axes, metric_group):
            scale = 100 if percent else 1
            vals = np.array([absolute[k][metric]['estimate'] * scale for k in ORDER])
            lo = np.array([(absolute[k][metric]['estimate'] - absolute[k][metric]['ci95'][0]) * scale for k in ORDER])
            hi = np.array([(absolute[k][metric]['ci95'][1] - absolute[k][metric]['estimate']) * scale for k in ORDER])
            bars = ax.bar(range(len(ORDER)), vals, color=[COLORS[k] for k in ORDER],
                          yerr=np.array([lo, hi]), capsize=4)
            ax.set_title(title)
            ax.set_xticks(range(len(ORDER)))
            ax.set_xticklabels([LABELS[k] for k in ORDER], rotation=60, ha='right', fontsize=8)
            ax.grid(axis='y', alpha=.25)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f'{val:.1f}' if percent else f'{val:.4f}',
                        ha='center', va='bottom', fontsize=7)
        fig.suptitle('Pruned GBDT and v5 development ablations (same examined cohorts)')
        fig.tight_layout()
        fig.savefig(ABL / f'{stem}.png', dpi=180)
        fig.savefig(ABL / f'{stem}.svg')
        plt.close(fig)
    # Differences from the historical full model, including the separate pruned architecture.
    fig,axes=plt.subplots(1,5,figsize=(25,6.5));variants=ORDER[1:]
    for ax,(metric,title,percent) in zip(axes,METRICS):
        scale=100 if percent else 1
        for yi,key in enumerate(variants):
            if key=='pruned_digest': item=paired['full_selected2d'][metric]
            else: item=report['paired_vs_full_selected2d'][key][metric]
            point=item['estimate']*scale;low,high=np.asarray(item['ci95'])*scale
            ax.errorbar(point,yi,xerr=[[point-low],[high-point]],fmt='o',color=COLORS[key],capsize=3)
        ax.axvline(0,color='black',lw=1,ls='--');ax.set_yticks(range(len(variants)));ax.set_yticklabels([LABELS[k] for k in variants],fontsize=7);ax.set_title(title+' Δ vs full',fontsize=9);ax.grid(axis='x',alpha=.25)
    fig.suptitle('Paired seed-cluster differences from historical full Selected 2D (variant − full)')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(ABL/'paired_ablation_differences.png',dpi=180);fig.savefig(ABL/'paired_ablation_differences.svg');plt.close(fig)
    # Add a clearly marked absolute-level row and a paired-difference row to the README.
    readme=ABL/'README.md'; text=readme.read_text()
    text=text.replace('# Selected 2D v5 GBDT ablations','# Nutrition/FODMAP v5 ablations and Pruned GBDT comparison',1)
    intro='''\n## Pruned GBDT comparison\n\nThe overview charts now add **Pruned GBDT (online ridge)** as a separate architecture comparison against the historical full Selected 2D model and its ablations. It is not itself a single-component ablation. Both result sets use the same 45 cohorts and test patient IDs, verified from their saved selection manifests. Pruned GBDT was selected after these cohorts had already been oracle-scored during ablation development, so the comparison is post-selection development evidence, not independent confirmation. No models were rerun for this chart update.\n\nOn these cohorts, Pruned GBDT has the highest aggregate mean top-1 agreement (38.5%), top-3 inclusion (67.9%), and top-5 inclusion (79.0%), and the lowest mean top-1 regret (0.02433) and factual MSE (0.011290) among the plotted full model and variants. This ranks the observed means; it does not establish universal superiority. Paired seed-cluster contrasts with the individual variants are saved in `pruned_digest_reference.json`; some intervals include zero.\n\n| Model | Top-1 | Top-3 | Top-5 | Regret | Factual MSE |\n|---|---:|---:|---:|---:|---:|\n| Pruned GBDT (online ridge) | 38.5% [32.9, 44.2] | 67.9% [63.5, 72.4] | 79.0% [75.3, 82.7] | 0.02433 [0.01888, 0.02991] | 0.011290 [0.010722, 0.011896] |\n| Historical full Selected 2D | 32.9% [29.1, 36.9] | 60.1% [56.0, 64.4] | 72.3% [68.7, 76.0] | 0.02727 [0.02183, 0.03281] | 0.011948 [0.011448, 0.012503] |\n\n'''
    if '## Pruned GBDT comparison' not in text:
        pos=text.index('\n## Results')
        text=text[:pos]+intro+text[pos:]
    # Update README figure framing and terminology without rewriting historical ablation definitions.
    text=text.replace('Differences are variant minus full Selected 2D, paired by seed cluster;', 'Ablation differences are variant minus the historical full Selected 2D, paired by seed cluster;')
    text=text.replace('![Ablation metric levels](ablation_metrics.png)','![Ablation metric levels with Pruned GBDT](ablation_metrics.png)')
    text=text.replace('![Paired differences](paired_ablation_differences.png)','![Paired differences from full Selected 2D, including Pruned GBDT](paired_ablation_differences.png)')
    text=text.replace('## Charts\n\n![Ablation metric levels with Pruned GBDT](ablation_metrics.png)',
        '## Charts\n\n![Ranking metrics: top-1, top-3, and top-5](ablation_ranking_metrics.png)\n\n![Prediction metrics: regret and factual MSE](ablation_prediction_error_metrics.png)\n\n![Ablation metric levels with Pruned GBDT](ablation_metrics.png)')
    if 'The Pruned GBDT paired difference versus historical full Selected 2D is included in the paired chart.' not in text:
        text=text.replace('The updated overview charts above include this additional ablation.','The overview charts also include the separate Pruned GBDT comparison; it is not an ablation of the historical EKF model.')
    readme.write_text(text)
    print(f'Updated {ABL}: added Pruned GBDT from saved scored outputs only.')

if __name__=='__main__': main()
