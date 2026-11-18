#!/usr/bin/env python3
"""Summarize and plot seed-303 split metrics in the shared DIGEST figure bundle."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'comparisons/food_recommendation_augmented'
SOURCE=BASE/'results_nutrition_fodmap_v5_1000_patients_seed303_split_metrics/split_metrics_by_cohort.csv'
OUT=BASE/'DIGEST_Figures'
LABELS={'selected2d':'DIGEST + online ridge','population_only':'DIGEST (population only)',
 'missing_fodmap_zero':'DIGEST (FODMAP sensitivity)','doflow':'DoFlow',
 'g_transformer':'G-Transformer','g_net':'G-Net','causal_transformer':'Causal Transformer'}
COLORS={'selected2d':'#2a78d6','population_only':'#898780','missing_fodmap_zero':'#52514e',
 'doflow':'#eb6834','g_transformer':'#1bad7a','g_net':'#eda100','causal_transformer':'#e87ba4'}
ORDER=['selected2d','missing_fodmap_zero','population_only','g_transformer','g_net','causal_transformer','doflow']
SPLITS=['train','validation','test']

def main():
    with SOURCE.open(newline='') as f: rows=list(csv.DictReader(f))
    rng=np.random.default_rng(303150)
    summary=[]
    for split in SPLITS:
        for method in ORDER:
            subset=[r for r in rows if r['split']==split and r['method']==method]
            seeds=sorted({int(r['seed']) for r in subset})
            seed_vals={}
            for metric in ('top1_accuracy','top1_regret'):
                seed_vals[metric]=np.array([np.mean([float(r[metric]) for r in subset if int(r['seed'])==s]) for s in seeds])
            for metric in ('top1_accuracy','top1_regret'):
                vals=seed_vals[metric]
                boot=vals[rng.integers(0,len(vals),size=(12000,len(vals)))].mean(axis=1)
                ci=np.quantile(boot,[.025,.975])
                summary.append({'split':split,'method':method,'model':LABELS[method],
                    'metric':metric,'estimate':float(vals.mean()),'ci95_low':float(ci[0]),
                    'ci95_high':float(ci[1]),'seed_clusters':len(seeds),
                    'cohorts':len(subset)})
    summary_path=OUT/'v5_1000_patients_seed303_split_metrics_summary.csv'
    with summary_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    cohort_path=OUT/'v5_1000_patients_seed303_split_metrics_by_cohort.csv'
    with cohort_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    fig,axs=plt.subplots(3,2,figsize=(13,11),sharey='row')
    y=np.arange(len(ORDER))
    for row_i,split in enumerate(SPLITS):
        for col_i,metric in enumerate(('top1_accuracy','top1_regret')):
            ax=axs[row_i,col_i]
            vals=np.array([next(float(r['estimate']) for r in summary if r['split']==split and r['method']==m and r['metric']==metric) for m in ORDER])
            lo=np.array([next(float(r['ci95_low']) for r in summary if r['split']==split and r['method']==m and r['metric']==metric) for m in ORDER])
            hi=np.array([next(float(r['ci95_high']) for r in summary if r['split']==split and r['method']==m and r['metric']==metric) for m in ORDER])
            ax.barh(y,vals,color=[COLORS[m] for m in ORDER],height=.66,zorder=2)
            ax.errorbar(vals,y,xerr=np.array([vals-lo,hi-vals]),fmt='none',ecolor='#303030',capsize=2.8,lw=1,zorder=3)
            for yi,(v,h) in enumerate(zip(vals,hi)):
                pad=(.02 if metric=='top1_accuracy' else .0015)
                ax.text(h+pad,yi,f'{v:.3f}',va='center',ha='left',fontsize=8,color='#222')
            ax.grid(axis='x',alpha=.23,zorder=0);ax.spines[['top','right']].set_visible(False)
            ax.set_title({'top1_accuracy':'Top-1 accuracy','top1_regret':'Top-1 regret'}[metric]+' · '+split.title())
            ax.set_xlabel('Accuracy' if metric=='top1_accuracy' else 'Mean top-choice regret')
            ax.set_xlim(0,1.0 if metric=='top1_accuracy' else max(.07,float(hi.max())*1.22))
            ax.set_yticks(y)
            if col_i==0: ax.set_yticklabels([LABELS[m] for m in ORDER])
    for row_i in range(len(SPLITS)): axs[row_i,0].invert_yaxis()
    fig.suptitle('Training, validation, and test performance · v5 · 1,000 patients · seed 303',fontsize=14,y=.995)
    fig.text(.5,.008,'Models fit on training patients; settings selected by factual validation MSE. Bars show cohort averages; whiskers show 95% seed-cluster intervals. Lower regret is better.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.035,1,.975),h_pad=1.25,w_pad=1.6)
    name='v5_1000_patients_seed303_train_validation_test_top1_regret'
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
    readme=OUT/'README.md'
    with readme.open('a') as f:
        f.write('\nSeed-303 split-wise graphs and tables: `v5_1000_patients_seed303_train_validation_test_top1_regret.png` / `.pdf`, plus `v5_1000_patients_seed303_split_metrics_summary.csv` and `v5_1000_patients_seed303_split_metrics_by_cohort.csv`. Training/validation/test scores are descriptive split metrics; settings were selected by factual validation MSE.\n')
    print('WROTE',OUT/(name+'.png'))

if __name__=='__main__': main()
