#!/usr/bin/env python3
"""Refresh single-step figures to include the G-Net adaptation result."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4/single_step_results'
r=json.loads((RESULTS/'g_net_single_step/report.json').read_text())
methods=('selected2d','doflow','g_transformer','causal_transformer','g_net')
labels={'selected2d':'Selected 2D','doflow':'DoFlow','g_transformer':'G-Transformer adaptation','causal_transformer':'Causal Transformer adaptation','g_net':'G-Net adaptation'}
colors={'selected2d':'#4c78a8','doflow':'#f58518','g_transformer':'#54a24b','causal_transformer':'#b279a2','g_net':'#e45756'}
fig,axs=plt.subplots(1,2,figsize=(15,5.5))
for ax,metric,title in ((axs[0],'agreement','One-step oracle top-1 agreement by scenario'),(axs[1],None,'Agreement by oracle decision margin')):
    if metric:
        x=np.arange(3);width=.15
        scens=('no_predictive','weak','moderate')
        for j,m in enumerate(methods):
            y=[100*r['by_scenario'][m][s]['agreement'] for s in scens]
            ax.bar(x+(j-2)*width,y,width,label=labels[m],color=colors[m])
        ax.set_xticks(x,['No Predictive','Weak','Moderate']);ax.set_ylabel('Oracle top-1 agreement (%)');ax.set_title(title);ax.grid(axis='y',alpha=.25)
    else:
        for m in methods:
            pts=r['margin_curves'][m]
            ax.plot([p['mean_margin'] for p in pts],[100*p['agreement'] for p in pts],'o-',label=labels[m],color=colors[m])
        ax.set(xlabel='Oracle top-two margin',ylabel='Agreement (%)',title=title);ax.grid(alpha=.25)
handles,legends=axs[0].get_legend_handles_labels();fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,frameon=False)
fig.suptitle('One-step comparison on the same 45 confirmatory cohorts',y=1.08)
fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(RESULTS/'confirmatory_comparison.png',dpi=180,bbox_inches='tight');fig.savefig(RESULTS/'confirmatory_comparison.svg',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(15,5.5))
for ax,metric,title in ((axs[0],'agreement','One-step oracle agreement'),(axs[1],'expected_regret','One-step expected regret (lower is better)')):
    vals=[r['aggregate'][m][metric] for m in methods];ax.bar([labels[m] for m in methods],vals,color=[colors[m] for m in methods]);ax.set_title(title);ax.tick_params(axis='x',rotation=18);ax.grid(axis='y',alpha=.25)
fig.suptitle('Single-step model comparison on matching seeds and held-out patients');fig.tight_layout();fig.savefig(RESULTS/'g_transformer_comparison.png',dpi=180,bbox_inches='tight');fig.savefig(RESULTS/'g_transformer_comparison.svg',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5))
for m in methods:
    pts=r['margin_curves'][m];ax.plot([p['mean_margin'] for p in pts],[100*p['agreement'] for p in pts],'o-',label=labels[m],color=colors[m])
ax.set(xlabel='Oracle top-two margin',ylabel='Agreement (%)',title='One-step agreement by oracle margin');ax.grid(alpha=.25);ax.legend(frameon=False);fig.tight_layout();fig.savefig(RESULTS/'g_transformer_margin_curve.png',dpi=180);fig.savefig(RESULTS/'g_transformer_margin_curve.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5)); comps=list(r['paired_seed_vs_selected2d'])
for i,m in enumerate(comps):
    row=r['paired_seed_vs_selected2d'][m];mu=row['mean_difference_pp'];lo,hi=row['ci95_pp'];ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=4,color=colors[m]);ax.scatter(row['seed_differences_pp'],np.full(15,i)+np.linspace(-.08,.08,15),s=14,alpha=.5,color='#555')
ax.axvline(0,color='black',ls='--');ax.set_yticks(range(len(comps)),[f'{labels[m]} − Selected 2D' for m in comps]);ax.set_xlabel('Paired seed-cluster agreement difference (percentage points)');ax.set_title('One-step paired seed-cluster differences (95% CI)');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(RESULTS/'g_net_single_step/paired_seed_differences.png',dpi=180);fig.savefig(RESULTS/'g_net_single_step/paired_seed_differences.svg');plt.close(fig)
