"""Replay the saved winner with passive diagnostics; preserve historical models.

Population curves: epochs 0..40. Ranking curves: iterations 0..20, using
an instrumented copy of the original function with an observation-only callback.
The known historical ranking-gradient behavior is retained for reproducibility.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import copy
import hashlib
import inspect
import json
from pathlib import Path
import random
import time

import numpy as np

from run_expected_recommendation_study import dataset_and_split, write_json
from run_component_ablation import variants
from digest.model import JointSymptomRiskModel, PatientParameters, _prepare_population_transitions
from digest.synthetic import hierarchical_residual as residual
from digest.synthetic.adaptation import logit
from digest.synthetic.foods import food_graph, food_library
from digest.synthetic.oracle import oracle_recommendation_label


def prediction_metrics(truth, predicted):
    truth = np.asarray(truth); predicted = np.asarray(predicted)
    p = np.clip(predicted, 1e-12, 1-1e-12)
    squared = (truth-predicted)**2
    absolute = np.abs(truth-predicted)
    bce = -(truth*np.log(p)+(1-truth)*np.log1p(-p))
    result = {'count': len(truth), 'joint_mse': float(squared.mean()),
              'joint_rmse': float(np.sqrt(squared.mean())), 'joint_mae': float(absolute.mean()),
              'joint_soft_bce': float(bce.mean())}
    for j, domain in enumerate(('gi', 'mh')):
        result.update({f'{domain}_mse': float(squared[:, j].mean()),
                       f'{domain}_rmse': float(np.sqrt(squared[:, j].mean())),
                       f'{domain}_mae': float(absolute[:, j].mean()),
                       f'{domain}_soft_bce': float(bce[:, j].mean())})
    return result


def population_metrics(model, trajectories):
    actual, predicted = [], []
    for t in trajectories:
        for i in range(1, len(t.observations)):
            previous, target = t.observations[i-1:i+1]
            risk = model.rollout_do_risk([target.food], previous.symptoms, previous.context,
                                         history=t.observations[:i])[0]
            actual.append([target.symptoms.gi['abdominal_pain'], target.symptoms.mh['fatigue']])
            predicted.append([risk.gi['abdominal_pain'], risk.mh['fatigue']])
    result = prediction_metrics(actual, predicted)
    result['native_loss_proxy'] = model.training_loss(trajectories)
    return result


def prepare_recommendation_arrays(dataset, trajectories, model, prior):
    """Cache prefix-only Gaussian updates; no held-out outcome enters an update."""
    foods = food_library(); ids = [f.food_id for f in foods]
    precision = np.linalg.inv(np.asarray(prior['coefficient_covariance']))
    noise = prior['noise_variance']; heads = prior['heads']
    arrays = {key: [] for key in ('design', 'base_logits', 'posterior_map', 'posterior_offset',
                                  'oracle', 'observed', 'factual_index')}
    metadata = []
    for t in trajectories:
        x, y = residual.observed_design(model, t, prior)
        for i in range(1, len(t.observations)):
            previous, target = t.observations[i-1:i+1]
            # i-1 completed transitions before recommending target i.
            xp, yp = x[:i-1], y[:i-1]
            if len(xp):
                variance = np.linalg.inv(precision + np.kron(xp.T @ xp, np.eye(len(heads))) / noise)
                mapping = variance @ precision
                offset = variance @ ((xp.T @ yp).ravel() / noise)
            else:
                mapping = np.eye(len(precision)); offset = np.zeros(len(precision))
            designs, logits = [], []
            for food in foods:
                risk = model.rollout_do_risk([food], previous.symptoms, previous.context,
                                             history=t.observations[:i])[0]
                designs.append(residual.residual_design(model, food, previous.symptoms, previous.context,
                                                        t.observations[:i], prior))
                logits.append([logit(getattr(risk, domain)[symptom]) for domain, symptom in heads])
            label = oracle_recommendation_label(dataset.config, dataset.patients[t.patient_id],
                                                dataset.transitions[t.patient_id][i-1], foods)
            arrays['design'].append(designs); arrays['base_logits'].append(logits)
            arrays['posterior_map'].append(mapping); arrays['posterior_offset'].append(offset)
            arrays['oracle'].append([label['candidate_objectives'][f] for f in ids])
            arrays['observed'].append([target.symptoms.gi['abdominal_pain'], target.symptoms.mh['fatigue']])
            arrays['factual_index'].append(ids.index(target.food.food_id))
            metadata.append({'patient_id': t.patient_id, 'target_index': i, 'prefix_length': i})
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result['metadata'] = metadata
    return result


def cached_predictions(arrays, coefficients, personalize=True):
    coefficients = np.asarray(coefficients)
    if personalize:
        fitted = (np.einsum('nij,j->ni', arrays['posterior_map'], coefficients.ravel())
                  + arrays['posterior_offset']).reshape(-1, *coefficients.shape)
        delta = np.einsum('ncf,nfh->nch', arrays['design'], fitted)
    else:
        delta = np.einsum('ncf,fh->nch', arrays['design'], coefficients)
    outcomes = 1/(1+np.exp(-np.clip(arrays['base_logits']+delta, -40, 40)))
    return outcomes.mean(axis=2), outcomes


def recommendation_metrics(scores, oracle):
    order = np.argsort(scores, axis=1, kind='stable')
    optimal = np.argmin(oracle, axis=1); chosen = order[:, 0]
    idx = np.arange(len(scores))
    true_rank = np.argmax(order == optimal[:, None], axis=1)+1
    oracle_order = np.argsort(oracle, axis=1, kind='stable')
    chosen_rank = np.argmax(oracle_order == chosen[:, None], axis=1)+1
    regret = oracle[idx, chosen]-oracle[idx, optimal]
    error = (scores-scores[idx, optimal, None])-(oracle-oracle[idx, optimal, None])
    mask = np.arange(scores.shape[1])[None, :] != optimal[:, None]
    e = error[mask].reshape(len(scores), -1)
    huber = np.where(np.abs(e) <= 1, .5*e**2, np.abs(e)-.5).mean(axis=1)
    class_losses = [huber[optimal == k].mean() for k in np.unique(optimal)]
    confusion = np.zeros((6, 6), dtype=int)
    np.add.at(confusion, (optimal, chosen), 1)
    per_food = []
    for k in range(6):
        support = int(confusion[k].sum()); n_pred = int(confusion[:, k].sum()); tp = int(confusion[k, k])
        per_food.append(dict(food_id=f'synthetic_food_{k}', support=support, predicted_count=n_pred,
                             precision=tp/n_pred if n_pred else None,
                             recall=tp/support if support else None,
                             f1=2*tp/(support+n_pred) if support+n_pred else None))
    return dict(count=len(scores), top1_accuracy=float(np.mean(chosen == optimal)),
                top2_accuracy=float(np.mean(true_rank <= 2)), top3_accuracy=float(np.mean(true_rank <= 3)),
                mean_reciprocal_rank=float(np.mean(1/true_rank)), mean_oracle_rank_of_choice=float(chosen_rank.mean()),
                mean_regret=float(regret.mean()), median_regret=float(np.median(regret)),
                p95_regret=float(np.quantile(regret, .95)), max_regret=float(regret.max()),
                within_0_001_regret=float(np.mean(regret <= .001)),
                within_0_005_regret=float(np.mean(regret <= .005)),
                pair_margin_mse=float(np.mean(e**2)),
                class_balanced_margin_huber=float(np.mean(class_losses)),
                macro_f1_supported_classes=float(np.mean([r['f1'] or 0 for r in per_food if r['support']])),
                balanced_accuracy_supported_classes=float(np.mean([r['recall'] for r in per_food if r['support']])),
                supported_classes=sum(r['support'] > 0 for r in per_food),
                confusion_matrix=confusion.tolist(), per_food=per_food)


def snapshot_metrics(arrays, coefficients):
    prior_scores, _ = cached_predictions(arrays, coefficients, personalize=False)
    scores, outcomes = cached_predictions(arrays, coefficients)
    prior_metrics = recommendation_metrics(prior_scores, arrays['oracle'])
    metrics = recommendation_metrics(scores, arrays['oracle'])
    factual = outcomes[np.arange(len(scores)), arrays['factual_index']]
    return dict(shared_prior_margin_loss=prior_metrics['class_balanced_margin_huber'],
                personalized_accuracy=metrics['top1_accuracy'], personalized_regret=metrics['mean_regret'],
                personalized_pair_margin_mse=metrics['pair_margin_mse'],
                factual_prediction=prediction_metrics(arrays['observed'], factual))


def observed_ranking_function(callback):
    """Insert one read-only callback after each original update; no algorithm edits."""
    tree = ast.parse(inspect.getsource(residual._ranking_refine_prior))
    function = tree.body[0]
    loop = next(node for node in function.body if isinstance(node, ast.For))
    loop.body.append(ast.Expr(value=ast.Call(func=ast.Name(id='_diagnostic_callback', ctx=ast.Load()),
                                           args=[ast.Call(func=ast.Name(id='locals', ctx=ast.Load()), args=[], keywords=[])], keywords=[])))
    namespace = dict(residual.__dict__); namespace['_diagnostic_callback'] = callback
    exec(compile(ast.fix_missing_locations(tree), '<ranking_diagnostics_copy>', 'exec'), namespace)
    return namespace['_ranking_refine_prior']


def replay(root, output, seed):
    manifest = json.loads((root/'manifest.json').read_text())
    for name, digest in manifest['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    dataset, train, validation = dataset_and_split(manifest, seed)
    winner = json.loads((root/'summary.json').read_text())['winner']
    bundle = root/'best_models'/f'seed_{seed}'
    config_info = json.loads((bundle/'bundle.json').read_text())['configuration']
    variant = config_info['variant']; config, overrides = variants()[variant]
    graph = food_graph(); random.seed(seed); np.random.seed(seed)
    transitions = _prepare_population_transitions(train)
    parameters = PatientParameters.from_population(train, graph); priors = parameters.clone()
    model = JointSymptomRiskModel(graph, parameters, component_config=config)
    reproduced = output/'replay_checkpoints'/f'seed_{seed}'/'model.json'
    trace_path = output/f'population_curves_seed_{seed}.json'
    completed = json.loads(trace_path.read_text())['curves'] if trace_path.exists() else []
    if reproduced.exists() and len(completed) == manifest['epochs']+1:
        trace = completed
        print('REUSE COMPLETED POPULATION TRACE', seed, flush=True)
    else:
        trace = []
        for epoch in range(manifest['epochs']+1):
            if epoch:
                parameters.train_epoch(transitions, graph, priors, learning_rate=manifest['learning_rate'],
                                       prior_strength=.02, l1_cross_domain=.001, component_config=config, **overrides)
            trace.append(dict(epoch=epoch, train=population_metrics(model, train),
                              validation=population_metrics(model, validation)))
            write_json(output/f'population_curves_seed_{seed}.json', {'seed': seed, 'configuration': winner, 'curves': trace})
            if epoch % 5 == 0: print('POPULATION', seed, epoch, trace[-1]['validation']['joint_soft_bce'], flush=True)
        model.save(reproduced)
    assert json.loads(reproduced.read_text()) == json.loads((bundle/'model.json').read_text()), 'Population checkpoint parameters differ'
    byte_identical = reproduced.read_bytes() == (bundle/'model.json').read_bytes()
    # JSON dictionary order may differ across processes without changing values.
    model = JointSymptomRiskModel.load(bundle/'model.json')
    print('POPULATION CHECKPOINT IDENTICAL', seed, flush=True)
    prior_path = root/'checkpoints'/f'seed_{seed}'/variant/'prior_ranking_0.0.json'
    prior = json.loads(prior_path.read_text())
    arrays = {name: prepare_recommendation_arrays(dataset, group, model, prior)
              for name, group in (('train', train), ('validation', validation))}
    ranking_trace = []
    anchor = np.asarray(prior['coefficients'])
    def record(coefficients, iteration):
        row = {'iteration': iteration, 'anchor_penalty': float(.05*np.sum((coefficients-anchor)**2))}
        for name, cached in arrays.items(): row[name] = snapshot_metrics(cached, coefficients)
        ranking_trace.append(row)
        write_json(output/f'ranking_curves_seed_{seed}.json', {'seed': seed, 'curves': ranking_trace})
        if iteration % 5 == 0: print('RANKING', seed, iteration, row['validation']['personalized_accuracy'], flush=True)
    record(anchor, 0)
    def observe(local): record(local['coefficients'], len(ranking_trace))
    refined = observed_ranking_function(observe)(model, copy.deepcopy(prior), train, dataset,
                                                config_info['ranking_weight'], ranking_mode=manifest['ranking_mode'])
    saved_prior = json.loads((bundle/'recommendation_prior.json').read_text())
    assert refined == saved_prior, 'Ranking prior differs'
    print('RANKING PRIOR IDENTICAL', seed, flush=True)
    final = {}; raw_rows = {}
    saved = json.loads((bundle/'validation_results.json').read_text())
    for name, cached in arrays.items():
        scores, outcomes = cached_predictions(cached, refined['coefficients'])
        factual = outcomes[np.arange(len(scores)), cached['factual_index']]
        final[name] = dict(recommendation=recommendation_metrics(scores, cached['oracle']),
                           prediction=prediction_metrics(cached['observed'], factual))
        rows = []
        for i, meta in enumerate(cached['metadata']):
            rows.append(dict(**meta, predicted_objectives=scores[i].tolist(), oracle_objectives=cached['oracle'][i].tolist(),
                             observed=cached['observed'][i].tolist(), predicted_factual=factual[i].tolist()))
        raw_rows[name] = rows
        if name == 'validation':
            ids = [f.food_id for f in food_library()]
            for i, row in enumerate(saved['rows']):
                assert (row['patient_id'], row['target_index']) == (rows[i]['patient_id'], rows[i]['target_index'])
                np.testing.assert_allclose(scores[i], [row['predicted_objectives'][f] for f in ids], rtol=0, atol=1e-10)
                assert ids[int(np.argmin(scores[i]))] == row['model_food_id']
            assert final[name]['recommendation']['top1_accuracy'] == saved['top1_accuracy']
            for domain in ('gi', 'mh'):
                assert abs(final[name]['prediction'][f'{domain}_rmse'] - saved['prediction_rmse'][domain]) < 1e-10
    write_json(output/f'final_metrics_seed_{seed}.json', {'seed': seed, 'metrics': final})
    write_json(output/f'predictions_seed_{seed}.json', {'seed': seed, 'rows': raw_rows})
    write_json(output/f'replay_verification_seed_{seed}.json', dict(seed=seed, population_checkpoint_byte_identical=byte_identical, population_checkpoint_parameters_identical=True,
               ranking_prior_identical=True, all_validation_choices_identical=True,
               validation_candidate_scores_max_allowed_error=1e-10,
               original_model_sha256=hashlib.sha256((bundle/'model.json').read_bytes()).hexdigest(),
               original_prior_sha256=hashlib.sha256((bundle/'recommendation_prior.json').read_bytes()).hexdigest()))
    print('DONE', seed, flush=True)


def aggregate(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'train': '#1768ac', 'validation': '#d45d00'}
    curves = [json.loads((output/f'population_curves_seed_{seed}.json').read_text()) for seed in range(3)]
    ranks = [json.loads((output/f'ranking_curves_seed_{seed}.json').read_text()) for seed in range(3)]
    definitions = {
        'provenance': 'Deterministic replay of original winner, not historical epoch logs. Final population parameter values and ranking prior verified against original bundles; JSON key order may differ.',
        'scope': 'Original three training/validation splits. No test evaluation, early stopping, or model reselection.',
        'population_stage': 'Epochs 0..40; no patient adapter during these curves. Factual soft-label BCE, MSE, RMSE and MAE use the rollout path with observed prefixes.',
        'native_loss_proxy': 'Existing model.training_loss diagnostic: weighted symptom/burden cross-entropies and coupling auxiliaries. Excludes parameter priors/L1 penalties; not the complete optimizer objective.',
        'ranking_stage': 'Iterations 0..20 after loading the original fitted unranked hierarchical prior. Shared-prior class-balanced Huber loss compares each oracle-best food with all alternatives; observed-prefix personalization metrics are separate.',
        'ranking_limitation': 'Original two-head gradient broadcasting behavior preserved to reproduce the saved experiment; these curves do not validate that gradient implementation.',
        'em_stage': 'The 30-step empirical-Bayes prior fitting stage is loaded from its saved output, not replayed or plotted.',
        'train_metrics': 'In-sample patients used to fit the population model and shared prior; online patient updates use only their observed prefixes. Not generalization estimates.',
        'uncertainty': 'Repeated patients across splits; raw pooled decisions are not independent observations.',
        'macro_metrics': 'Macro F1 and balanced accuracy average only classes with positive true support; food 2 has zero support and its recall is null, not zero.',
        'ranking_weight': 'Original code applies 0.25 as an update-step multiplier.',
        'prefix_metrics': 'Descriptive grouping by available observation count; time/state composition can also change across bins.',
    }
    pooled = {}; pooled_rows = {}; bins = {}
    for split in ('train', 'validation'):
        rows = [r for seed in range(3) for r in json.loads((output/f'predictions_seed_{seed}.json').read_text())['rows'][split]]
        pooled_rows[split] = rows
        scores = np.asarray([r['predicted_objectives'] for r in rows]); oracle = np.asarray([r['oracle_objectives'] for r in rows])
        pooled[split] = dict(recommendation=recommendation_metrics(scores, oracle),
                             prediction=prediction_metrics([r['observed'] for r in rows], [r['predicted_factual'] for r in rows]))
        bins[split] = []
        for low, high in ((1,5), (6,10), (11,20), (21,30), (31,40), (41,49)):
            group = [r for r in rows if low <= r['prefix_length'] <= high]
            metric = recommendation_metrics(np.asarray([r['predicted_objectives'] for r in group]), np.asarray([r['oracle_objectives'] for r in group]))
            bins[split].append(dict(prefix_min=low, prefix_max=high, **metric))
    payload = dict(definitions=definitions, population_curves=curves, ranking_curves=ranks,
                   final_metrics=pooled, prefix_metrics=bins,
                   per_seed_metrics=[json.loads((output/f'final_metrics_seed_{s}.json').read_text()) for s in range(3)],
                   verification=[json.loads((output/f'replay_verification_seed_{s}.json').read_text()) for s in range(3)])
    write_json(output/'metrics.json', payload)
    write_json(output/'population_loss_curves.json', {'definitions': definitions, 'seeds': curves})
    write_json(output/'ranking_loss_curves.json', {'definitions': definitions, 'seeds': ranks})
    write_json(output/'recommendation_metrics.json', {'definitions': definitions, 'pooled': pooled, 'prefix_metrics': bins})
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for seed, record in enumerate(curves):
        for row, (key, title) in enumerate((('joint_soft_bce','Factual soft-label cross-entropy'),('native_loss_proxy','Native loss diagnostic (not full objective)'))):
            ax = axes[row,seed]
            for split in colors:
                ax.plot([r['epoch'] for r in record['curves']], [r[split][key] for r in record['curves']], label=split.title(), color=colors[split])
            ax.set(title=f'{title}\nSplit {seed}', xlabel='Population training epoch', ylabel='Loss');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Winner: population-stage training and validation losses (replayed)')
    fig.savefig(output/'population_loss_curves.png',dpi=180);plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for seed, record in enumerate(curves):
        for row, domain in enumerate(('gi','mh')):
            ax=axes[row,seed]
            for split in colors: ax.plot([r['epoch'] for r in record['curves']], [r[split][domain+'_rmse'] for r in record['curves']], label=split.title(), color=colors[split])
            ax.set(title=f'{domain.upper()} factual RMSE — split {seed}', xlabel='Population training epoch',ylabel='RMSE');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Population predictions before patient adaptation')
    fig.savefig(output/'population_rmse_curves.png',dpi=180);plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for seed, record in enumerate(ranks):
        for row,(key,title) in enumerate((('shared_prior_margin_loss','Shared-prior margin loss'),('personalized_accuracy','Personalized recommendation accuracy'))):
            ax=axes[row,seed]
            for split in colors:
                ax.plot([r['iteration'] for r in record['curves']], [r[split][key] for r in record['curves']],label=split.title(),color=colors[split])
            ax.set(title=f'{title}\nSplit {seed}',xlabel='Ranking refinement iteration',ylabel='Loss' if row==0 else 'Accuracy');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Ranking-stage replay — original update implementation retained')
    fig.savefig(output/'ranking_loss_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for split in colors:
        x=range(len(bins[split])); labels=[f"{r['prefix_min']}–{r['prefix_max']}" for r in bins[split]]
        axes[0].plot(x,[100*r['top1_accuracy'] for r in bins[split]],'o-',label=split.title(),color=colors[split])
        axes[1].plot(x,[r['mean_regret'] for r in bins[split]],'o-',label=split.title(),color=colors[split])
    for ax in axes: ax.set_xticks(list(x),labels);ax.set_xlabel('Available patient observations');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Exact-match accuracy (%)');axes[1].set_ylabel('Mean expected regret')
    fig.suptitle('Final personalized model by observed prefix length')
    fig.savefig(output/'prefix_performance.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,split in zip(axes,colors):
        confusion=np.asarray(pooled[split]['recommendation']['confusion_matrix'])
        totals=confusion.sum(axis=1);norm=np.divide(confusion,totals[:,None],out=np.zeros(confusion.shape,float),where=totals[:,None]!=0)
        masked=np.ma.array(norm,mask=np.broadcast_to(totals[:,None]==0,norm.shape))
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#dddddd')
        ax.imshow(masked,vmin=0,vmax=1,cmap=cmap)
        for i in range(6):
            for j in range(6):ax.text(j,i,f'{100*norm[i,j]:.1f}%' if totals[i] else 'N/A',ha='center',va='center',fontsize=8,color='white' if norm[i,j]>.5 else 'black')
        ax.set_xticks(range(6),[str(i) for i in range(6)]);ax.set_yticks(range(6),[f'{i} (n={totals[i]})' for i in range(6)])
        ax.set(title=split.title(),xlabel='Predicted food ID',ylabel='Oracle food ID (support)')
    fig.suptitle('Final personalized confusion matrices — row percentages; food 2 has no true support')
    fig.savefig(output/'confusion_matrices.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    keys=['top1_accuracy','top2_accuracy','top3_accuracy','mean_reciprocal_rank','macro_f1_supported_classes']
    labels=['Top-1','Top-2','Top-3','MRR','Macro F1\n5 supported classes']
    for offset,split in zip((-.18,.18),colors):
        axes[0].bar(np.arange(len(keys))+offset,[pooled[split]['recommendation'][k] for k in keys],width=.36,label=split.title(),color=colors[split])
        axes[1].bar(np.arange(2)+offset,[pooled[split]['prediction'][d+'_rmse'] for d in ('gi','mh')],width=.36,label=split.title(),color=colors[split])
    axes[0].set_xticks(range(len(keys)),labels);axes[0].set_ylim(0,1);axes[0].set_title('Recommendation metrics')
    axes[1].set_xticks(range(2),['GI','MH']);axes[1].set_title('Factual prediction RMSE after patient adaptation')
    for ax in axes:ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('Final model — training patients are in-sample')
    fig.savefig(output/'final_metrics.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for split in colors:
        rows=pooled_rows[split];scores=np.asarray([r['predicted_objectives'] for r in rows]);oracle=np.asarray([r['oracle_objectives'] for r in rows])
        regrets=np.sort(oracle[np.arange(len(rows)),scores.argmin(axis=1)]-oracle.min(axis=1))
        ax.step(regrets,np.arange(1,len(regrets)+1)/len(regrets),where='post',label=split.title(),color=colors[split])
    ax.set(xlabel='Expected burden regret',ylabel='Fraction of decisions at or below regret',title='Final personalized recommendation regret');ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'regret_distribution.png',dpi=180);plt.close(fig)
    (output/'README.md').write_text('# Winner loss curves and diagnostics\n\n'+ '\n\n'.join(f'**{k}:** {v}' for k,v in definitions.items()) + '\n\n'
        'All PNG plots have their numerical data in metrics.json. population_loss_curves.json and ranking_loss_curves.json contain stage-specific traces. '
        'recommendation_metrics.json contains final pooled metrics and prefix groups. Per-seed JSON files and prediction rows are also retained. '
        'Training has 8,820 pooled decisions; validation has 2,940, with repeated patients across seeds. No class-2 recall is inferred.\n')
    print(json.dumps(pooled,indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--seed',type=int,choices=(0,1,2));group.add_argument('--aggregate',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.aggregate:aggregate(args.study,args.output)
    else:replay(args.study,args.output,args.seed)
