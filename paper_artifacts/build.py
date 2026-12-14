#!/usr/bin/env python3
"""Rebuild submitted Evo-MAPF figures and tables from curated numerical evidence."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from plotting import appendix_examples, appendix_results, evolution, evolution_style
from plotting import lineage, lineage_helpers, main_results

ROOT = Path(__file__).resolve().parent


def save_table(frame, name, output):
    frame.to_csv(output / f'{name}.csv', index=False)
    # A plain Markdown rendering keeps the numerical evidence readable on GitHub.
    def display(value):
        if pd.isna(value): return '—'
        return f'{value:.6g}' if isinstance(value, (float, np.floating)) else str(value)
    header = '| ' + ' | '.join(map(str, frame.columns)) + ' |\n'
    separator = '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |\n'
    body = ''.join('| ' + ' | '.join(display(v) for v in row) + ' |\n'
                   for row in frame.itertuples(index=False, name=None))
    (output / f'{name}.md').write_text(header + separator + body)


def load_evaluation(name):
    if name == 'main':
        frame = pd.read_csv(ROOT/'data/evaluation/appendix_direct.csv')
        settings = pd.read_csv(ROOT/'data/evaluation/main_settings.csv')
        frame = frame.merge(settings,on=['map_name','num_agents','episode_limit'],validate='many_to_one')
    else:
        frame = pd.read_csv(ROOT / 'data/evaluation' / f'{name}.csv')
    # Recompute paired quantities from the supplied method and expert records.
    keys = ['scenario_id', 'map_name', 'num_agents', 'seed']
    reference = frame.loc[frame['method'].eq('LaCAM3'), keys + ['CSR', 'SoC']]
    reference = reference.rename(columns={'CSR': 'lacam_CSR', 'SoC': 'lacam_SoC'})
    frame = frame.drop(columns=['lacam_CSR', 'lacam_SoC', 'joint_success',
                                'relative_soc_joint_success', 'collision_total'], errors='ignore')
    frame = frame.merge(reference, on=keys, how='left', validate='many_to_one')
    if frame['lacam_CSR'].isna().any():
        raise ValueError(f'Missing paired LaCAM3 rows in {name}')
    frame['joint_success'] = frame.CSR.eq(1) & frame.lacam_CSR.eq(1)
    frame['relative_soc_joint_success'] = np.where(
        frame.joint_success, frame.SoC / frame.lacam_SoC, np.nan)
    frame['collision_total'] = frame.a_collisions + frame.o_collisions
    frame.loc[frame['method'].eq('LaCAM3'), 'collision_total'] = np.nan
    return frame


def evaluation(output, figures):
    main_results.FIGURE_DIR = appendix_results.FIGURE_DIR = figures
    main = load_evaluation('main')
    # The final main display shares its measurements with the extended suite,
    # but retains the main figure's archived pointwise bootstrap stream.
    points = main_results.aggregate_points(main)
    save_table(points, 'main_points', output)
    annotations = main_results.build_annotation_comparisons(points)
    main_results.plot_branded_figure(
        points, stem='main_results', style=main_results.PAPER_BRANDED_STYLE,
        tick_overrides=main_results.PAPER_TICK_OVERRIDES,
        relative_metric='relative_soc_unfiltered_mean',
        relative_low='relative_soc_unfiltered_bootstrap95_low',
        relative_high='relative_soc_unfiltered_bootstrap95_high',
        relative_label='Relative SoC', annotations=annotations,
        relative_limits=main_results.UNFILTERED_RELATIVE_SOC_LIMITS,
        include_collisions=False)
    frames = {'main': main}
    point_frames = {'main': points}
    appendix_results.register_branded_font()
    for name, mode in [('appendix_direct', 'unshielded'), ('appendix_shielded', 'cs_pibt')]:
        frame = load_evaluation(name)
        p = appendix_results.aggregate_points(frame, mode)
        save_table(p, f'{name}_points', output)
        appendix_results.plot_mode(p, mode, appendix_results.build_annotation_comparisons(p, mode))
        frames[name], point_frames[name] = frame, p
    # Each setting has 32 scenarios. Missing H-MAGAT Paris points count as
    # unsuccessful preprocessing for end-to-end CSR, but remain absent in curves.
    totals = []
    for name, frame in frames.items():
        denominator = 1120 if name == 'main' else 1920
        for method, rows in frame.groupby('method'):
            totals.append(dict(suite=name, method=method, observed_scenarios=len(rows),
                               scheduled_scenarios=denominator, successes=int(rows.CSR.sum()),
                               csr=float(rows.CSR.sum()/denominator)))
    totals = pd.DataFrame(totals)
    save_table(totals, 'aggregate_completion', output)
    direct = totals[totals.suite.eq('appendix_direct')].set_index('method').csr
    shielded = totals[totals.suite.eq('appendix_shielded')].set_index('method').csr
    effect = pd.DataFrame({'direct_csr_pct':100*direct, 'cs_pibt_csr_pct':100*shielded})
    effect['change_percentage_points'] = effect.cs_pibt_csr_pct-effect.direct_csr_pct
    save_table(effect.drop(index='LaCAM3').reset_index(), 'shielding_effect', output)
    paired = main.groupby(['map_name','num_agents','method']).CSR.mean().unstack('method')
    differences = (paired['Evo-MAPF']-paired['LC-MAPF']).to_numpy()
    rng = np.random.default_rng(appendix_results.BOOTSTRAP_SEED)
    samples = rng.choice(differences,size=(10000,len(differences)),replace=True).mean(axis=1)*100
    save_table(pd.DataFrame([dict(comparison='Evo-MAPF minus LC-MAPF',
        difference_percentage_points=100*differences.mean(),
        ci95_low=np.quantile(samples,0.025),ci95_high=np.quantile(samples,0.975),
        settings=len(differences),bootstrap_samples=10000,
        bootstrap_seed=appendix_results.BOOTSTRAP_SEED,
        seed_origin='Final pointwise bootstrap seed; aggregate seed was not archived')]),
        'main_completion_difference',output)
    collision_means = main.groupby('method').collision_total.mean()
    save_table(pd.DataFrame([dict(
        improved_settings=int((differences > 0).sum()),
        tied_settings=int((differences == 0).sum()),
        regressed_settings=int((differences < 0).sum()),
        lc_mapf_collision_proposals=collision_means['LC-MAPF'],
        evo_mapf_collision_proposals=collision_means['Evo-MAPF'],
        collision_reduction_pct=100*(1-collision_means['Evo-MAPF']/collision_means['LC-MAPF']))]),
        'main_comparison',output)
    comparisons = []
    for name, p in point_frames.items():
        base = p[p.method.eq('LC-MAPF')]
        evolved = p[p.method.eq('Evo-MAPF')]
        joined = base.merge(evolved, on=['family','agent_count'], suffixes=('_base','_evolved'))
        eligible = joined[(joined.joint_success_count_base >= 16) &
                          (joined.joint_success_count_evolved >= 16)]
        rel = 'relative_soc_unfiltered_mean'
        comparisons.append(dict(suite=name, common_settings=len(eligible),
            lc_mapf_relative_soc=eligible[rel+'_base'].mean(),
            evo_mapf_relative_soc=eligible[rel+'_evolved'].mean(),
            relative_soc_reduction_pct=100*(1-eligible[rel+'_evolved'].mean()/eligible[rel+'_base'].mean())))
    save_table(pd.DataFrame(comparisons), 'common_support_cost', output)
    schedule = frames['appendix_direct'].groupby(['map_name','num_agents']).agg(
        horizon=('episode_limit','first'), scenarios=('scenario_id','nunique')).reset_index()
    save_table(schedule, 'test_schedule', output)
    shutil.copyfile(ROOT/'data/evaluation/method_availability.csv', output/'method_availability.csv')
    return frames


def adaptation(output):
    final = pd.read_csv(ROOT/'data/adaptation/final_summaries.csv')
    checkpoints = pd.read_csv(ROOT/'data/adaptation/checkpoint_summaries.csv')
    for frame in (final, checkpoints):
        frame['mean_soc'] = (frame.city_soc + frame.warehouse_soc)/2
    selected = checkpoints.loc[checkpoints.groupby(['recipe','candidate']).mean_soc.idxmin()].copy()
    for name, frame, baseline in [('adaptation_final',final,'candidate_heavy_kl'),
                                  ('adaptation_selected',selected,'combined')]:
        result = frame.groupby('recipe').agg(runs=('candidate','nunique'),
            city_soc=('city_soc','mean'), warehouse_soc=('warehouse_soc','mean'),
            mean_soc=('mean_soc','mean')).reset_index()
        ref = result.loc[result.recipe.eq(baseline)].iloc[0]
        for field in ['city_soc','warehouse_soc','mean_soc']:
            result[field+'_increase_pct'] = 100*(result[field]/ref[field]-1)
        save_table(result,name,output)
    last = checkpoints[checkpoints.step.eq(20000)]
    selected = selected.merge(last[['recipe','candidate','mean_soc']],on=['recipe','candidate'],suffixes=('','_final'))
    selected['gain_vs_final'] = selected.mean_soc_final-selected.mean_soc
    save_table(selected,'selected_checkpoints',output)
    save_table(selected.groupby('recipe').agg(runs=('candidate','count'),
        improved_runs=('gain_vs_final',lambda values: int(values.gt(0).sum())),
        mean_gain_vs_final=('gain_vs_final','mean')).reset_index(),
        'checkpoint_selection_gains',output)


def generator_analysis(output):
    candidates = pd.read_csv(ROOT/'data/evolution/candidates.csv')
    maps = pd.read_csv(ROOT/'data/generator_analysis/map_descriptors_per_candidate.csv')
    trajectories = pd.read_csv(ROOT/'data/generator_analysis/trajectory_descriptors_per_candidate.csv')
    families = []
    for family, rows in candidates.groupby('family',sort=False):
        m = maps[maps.family.eq(family)]
        families.append(dict(family=family, share_pct=100*len(rows)/len(candidates),
            obstacle_density_pct=100*m.obstacle_density_median.mean(),
            branching_per_100_free=100*m.junctions_per_free_median.mean(),
            open_2x2_per_100_free=100*m.open_2x2_per_free_median.mean()))
    save_table(pd.DataFrame(families),'generator_collection',output)
    records = []
    candidates['outcome'] = np.where(candidates.positive.eq(1),'positive',
                                    np.where(candidates.finetuned.eq(1),'nonpositive','not_finetuned'))
    fields = [('Expert-Policy Gap',candidates,'adversarial_gap',1),
        ('Open 2x2 / 100 free',maps,'open_2x2_per_free_median',100),
        ('Branching / 100 free',maps,'junctions_per_free_median',100),
        ('Articulation / 100 free',maps,'articulation_per_free_median',100),
        ('Wait actions / agent-step',trajectories,'waits_per_agent_step_median',1),
        ('Nearby-agent pairs / step',trajectories,'proximity_pairs_per_step_median',1),
        ('Crossing events / step',trajectories,'crossing_events_per_step_median',1),
        ('2x2 rotation events / step',trajectories,'rotation_2x2_events_per_step_median',1),
        ('Bottleneck traversals / step',trajectories,'bottleneck_throughput_per_step_median',1)]
    for label, data, field, scale in fields:
        record = dict(descriptor=label)
        for outcome in ['positive','nonpositive']:
            values = pd.to_numeric(data.loc[data.outcome.eq(outcome),field],errors='coerce').dropna()*scale
            record.update({outcome+'_n':len(values), outcome+'_mean':values.mean(), outcome+'_std':values.std(ddof=1)})
        records.append(record)
    save_table(pd.DataFrame(records),'generator_descriptors',output)
    promotions = pd.read_csv(ROOT/'data/evolution/promotions.csv')
    summary = pd.DataFrame([dict(evaluated=len(candidates),
        connectivity_passes=int(candidates.connectivity_passed.sum()),
        expert_passes=int(candidates.lacam_passed.sum()),fine_tunings=int(candidates.finetuned.sum()),
        positive_fine_tunings=int(candidates.positive.sum()),policy_updates=len(promotions),
        initial_validation_soc=promotions.iloc[0].verified_soc_before,
        final_validation_soc=promotions.iloc[-1].verified_soc_after,
        validation_reduction_pct=promotions.iloc[-1].cumulative_reduction_pct)])
    save_table(summary,'evolution_summary',output)


def examples(figures):
    evolution.WORK = lineage.WORK = figures
    evolution_style.configure_branded_style()
    run = evolution_style.load_evolution()
    evolution.render(run)
    run, insights = lineage_helpers.load_inputs()
    lineage.render(run, insights, lineage_helpers.lineage_positions(run.candidates))
    appendix_examples.OUT = figures
    appendix_examples.configure_fonts()
    for function in [appendix_examples.build_validation_layouts,
                     appendix_examples.build_ablation_generator_panel,
                     appendix_examples.build_connectivity_examples,
                     appendix_examples.build_generator_evolution,
                     appendix_examples.build_semantic_memory]:
        function()
    fig, axes = plt.subplots(2,3,figsize=(7,4.8))
    for column,(prefix,label) in enumerate([('promoted-p1-rooms','Rooms / districts'),
                                          ('promoted-p2-organic','Organic / random'),
                                          ('promoted-p3-mixed','Mixed phenotype')]):
        for seed in [0,1]:
            axes[seed,column].imshow(Image.open(ROOT/'assets/maps'/f'{prefix}_32x32_seed{seed}.png'))
            axes[seed,column].set_title(f'{label}\nseed {seed}',fontsize=9)
            axes[seed,column].axis('off')
    fig.tight_layout()
    for suffix in ['png','pdf']: fig.savefig(figures/f'generator_gallery.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    # These two composed illustrations are included reference artwork.
    for original,name in [('visual_abstract','graphical_abstract'),('method3','method')]:
        shutil.copyfile(ROOT/'reference'/f'{original}.png',figures/f'{name}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'build')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    figures, tables = output/'figures',output/'tables'
    figures.mkdir(parents=True,exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
    print('Recomputing evaluation summaries and plots',flush=True)
    evaluation(tables,figures)
    print('Recomputing adaptation and generator tables',flush=True)
    adaptation(tables);generator_analysis(tables)
    protocol=json.loads((ROOT/'data/protocol.json').read_text())
    for name,rows in protocol.items(): save_table(pd.DataFrame(rows),name,tables)
    print('Rebuilding evolution, lineage, and appendix examples',flush=True)
    examples(figures)
    print(f'Wrote figures and tables to {output}',flush=True)


if __name__ == '__main__':
    main()
