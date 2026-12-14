# Data dictionary and aggregation

All CSVs have a header. Empty numeric fields mean no measurement at that stage. Scientific program identifiers are retained to join the evidence; they are unrelated to filesystem locations. Percentages in derived tables are distinguished by `_pct` or `percentage_points`; CSR/ISR and unscaled input descriptors are fractions.

## Policy evaluation

`data/evaluation/appendix_direct.csv` and `appendix_shielded.csv` each contain **11,296 measured scenario-method records**: 353 setting-method points × 32 scenarios. The schedule has 60 settings × 32 scenarios = **1,920** per method. Five methods cover all settings; H-MAGAT has 1,696 completed preprocessing cases and no rollout for 224 Paris scenarios. `method_availability.csv` records this omission separately for each execution mode. There are six methods including the LaCAM3 reference.

`main_settings.csv` selects the manuscript's **35 settings × 32 = 1,120 scenarios** from the direct suite. It specifies family, agent count, and horizon; the final per-scenario measurements are shared with the appendix, rather than duplicated.

| Columns | Meaning / units |
| --- | --- |
| `scenario_id`, `map_name`, `num_agents`, `seed` | Shared scenario key, map family, population, and scenario seed. The identifier includes a short frozen identity suffix. Pair methods on these keys. |
| `point_kind` | Archived schedule-origin label (`original`, `extension`, `appendix_extension`, `appendix_scale_extension`, `dense_room_v2`); these all belong to the submitted final suite. |
| `episode_limit` | Common horizon H in simulation steps. |
| `method_id`, `method` | Frozen implementation identifier and display name. `base_init_800k` is initial LC-MAPF; `evolved2` is final Evo-MAPF. Suffixes distinguish shielding. |
| `status` | `ok` for completed scenarios, `incomplete` for unfinished learned rollouts, `timeout` for the eight LaCAM3 timeouts in each suite. |
| `CSR` | Complete success indicator, 0 or 1. |
| `ISR` | Fraction of agents reaching their goals. |
| `SoC` | Sum of per-agent arrival times, in agent-steps. Each unfinished agent contributes H. |
| `makespan` | Rollout completion length / horizon, in simulation steps. |
| `a_collisions`, `o_collisions` | Rejected agent-agent and obstacle-blocked move proposals, counted over the whole rollout. |
| `use_cs_pibt` | Whether a learned policy used CS-PIBT. Always false for LaCAM3, including its unchanged reference rows in the shielded suite. |

The builder joins each policy record to its LaCAM3 record before computing Relative SoC. It averages **per-scenario ratios** `SoC_policy / SoC_expert` over joint completions, rather than taking a ratio of mean costs. A plotted point needs at least one joint completion; the cross-policy aggregate comparison requires at least 16 joint completions **for each policy**, then weights their common eligible settings equally (31 main, 54 appendix direct, 60 shielded).

Pointwise CSR uses Wilson 95% intervals. Relative SoC uses 10,000 resamples of the jointly solved scenario ratios within a point; collision proposals use 10,000 resamples of all 32 counts. Both use percentile bounds at 2.5% and 97.5%. The archived pointwise random streams are preserved: main seed `20260716`, appendix seed `20260731`, combined with the original metric/method/family/population labels (and execution mode for the appendix) through each builder's deterministic seed derivation. This pairing keeps each ratio's policy and expert costs together. CSR differences resample the 35 paired setting differences 10,000 times with equal setting weights; see the missing aggregate-seed note in [SOURCES.md](SOURCES.md#archived-discrepancies).

Unavailable H-MAGAT Paris points stay absent from curves and conditional-cost summaries. Full-suite end-to-end CSR counts them as unsuccessful, retaining the 1,920 denominator. Collision proposals include unfinished rollouts; LaCAM3 proposal counts are excluded as incomparable. Direct POGEMA execution rejects conflicting proposals as waits. CS-PIBT changes the learned joint actions before execution.

These intervals condition on the released fixed policies. They do not estimate variation across training runs or evolutionary searches. The CSVs contain the metrics needed for the submitted summaries, not the maps, actions, and full trajectories needed to rerun these evaluations.

## Evolution history

`data/evolution/candidates.csv`: **84 evaluated candidates** in evaluation order. `ordinal` differs from `iteration_found` because search attempts need not yield an evaluated candidate. `program_id` / `program_short` identify archive entries; `code_id` identifies the generator source snapshot. `parent_id`, `parent_ordinal`, `root_id`, `root_strategy`, and `family` retain the lineage and root-family ancestry; `mutation_mode` records the proposal category. `run=July` identifies the submitted search.

`stage`, `stage_index`, `is_valid`, and the binary `connectivity_passed`, `lacam_passed`, `gap_passed`, `finetuned`, `positive`, `promoted` fields retain stage outcomes. The funnel is 84 candidates → 80 connectivity passes → 78 expert passes → 19 fine-tunings → 5 positive outcomes → 3 promotions. Positive adaptation and promotion are distinct: the latter also requires the update margin.

`connectivity_score` is the geometric mean of connected-component size fractions, as computed by [`count_connected_regions`](../problems/evomapf/problem_utils.py). For a map with `k` four-neighbor free-cell components of sizes `s_i` and `N` total free cells, the score is `exp((1 / k) * sum_i(log(s_i / N)))`. A map with no free cells scores 0; a single connected free-cell component scores 1.

`lacam_*` and `lc_mapf_*` contain the diagnostic CSR, ISR, and mean SoC on 200 scenarios with 32 agents. `adversarial_gap` is the allocation score computed by [`calculate_gap`](../problems/evomapf/validate.py):

```text
adversarial_gap = (expert_CSR - policy_CSR)
                + (expert_ISR - policy_ISR)
                + clip((policy_SoC - expert_SoC) / expert_SoC, 0, 3)
```

CSR and ISR are fractions; `clip(x, 0, 3)` bounds the cost term between 0 and 3. If policy ISR is missing, the ISR-gap term is 1; if policy SoC is missing, the cost term is 3. Expert SoC must be present and is positive after the expert-solver gate.

`improvement` is the evaluator's fitness / adaptation result; its original `-5001` sentinel means no accepted fine-tuning measurement. `soc_before`, `soc_after` are raw validation SoC for measured adaptations, with original `-1` sentinels when absent; `local_soc_reduction_pct` is empty when not measured. Use stage flags before interpreting these fields.

`events.csv`: **19** recorded promotion and meta-search events. `ordinal` places each event on the evaluated-candidate axis; `solution_iteration` is its search attempt index; `policy_iteration`, `policy_id`, `policy_label`, `policy_docstring` describe a search-strategy change when applicable (not an LC-MAPF weight identifier).

`promotions.csv`: **3** accepted policy updates at candidates 3, 23, and 81. `verified_soc_before/after` are the confirmed validation scores, with local and cumulative percentage reductions. They differ from some candidate-local evaluation records; the accepted-policy curve uses the verified promotion scores. Initial 11,665.1142 → final 8,917.4203 is a 23.5548% reduction. The published trajectory and genealogy stop at ordinal 83; the full final 84th record remains in the data and collection summaries.

`reflections.json`: candidate/lineage excerpts for candidates 18, 44, and 81, their paper abridgements, and referenced map images. These are selected scientific observations, not a complete model conversation archive.

## Adaptation and checkpoint selection

`data/adaptation/final_summaries.csv`: **32 runs** = eight final-checkpoint recipes × four generators A–D, all at 20,000 steps. `checkpoint_summaries.csv`: **264 measured checkpoint rows** = six recipes × four generators × 11 steps (0–20,000 at 2,000-step intervals).

Columns are `candidate` (A–D, matching `dataset_a.py`–`dataset_d.py`), `recipe`, `step`, `city_soc`, `warehouse_soc`, `city_scenarios=512`, and `warehouse_scenarios=92`. Scores are per-domain mean raw SoC in agent-steps. The selection score weights city and warehouse **equally**, despite their different scenario counts; published cells then average the four generators equally. Checkpoint selection independently chooses the smallest equal-domain score per recipe and generator (first measured step on a tie). It selects 24 checkpoints, improving on the final checkpoint in 20 runs.

| Recipe ID | Manuscript row |
| --- | --- |
| `baseline_batch` | Batch (16,6,6,4) |
| `reset_lr` | Optimizer reset, LR 3×10⁻⁴ |
| `kl_003`, `kl_010` | KL weight 0.03 / 0.10 |
| `freeze_encoder` | Freeze encoder |
| `freeze_heads` | Published as “Freeze action heads”; archived implementation mode is `heads_only`, see source note |
| `lora` | LoRA, decoder/action |
| `candidate_heavy_kl` | (8,4,4,16), KL 0.10 |
| `combined` | (8,4,4,16), reset, LR 3×10⁻⁴, KL 0.10 |

Percentage increases compare each final recipe against `candidate_heavy_kl`, and selected recipes against `combined`. Positive percentages are worse. `gain_vs_final` is final minus selected SoC. No intermediate weights or training data are required for this reaggregation.

## Generator descriptors and assets

`map_descriptors_per_candidate.csv` has **80** connectivity-valid generators, each summarized from **8 maps**. `trajectory_descriptors_per_candidate.csv` has the **19** fine-tuned generators, each summarized from **64 expert trajectories**. Both join to history via `code_id` / `program_short`; `family` is root ancestry and `outcome` is `positive`, `nonpositive`, or `not_finetuned`.

The retained `_median` fields are the original within-generator medians. Collection statistics average these per-generator values within ancestry; ancestry share uses all 84 candidates. The outcome table reports a mean and **sample standard deviation** across 5 positive and 14 nonpositive generators. It does not pool all map/trajectory samples.

| Descriptor | Input units / definition |
| --- | --- |
| `obstacle_density_median` | Blocked-cell fraction. |
| `junctions_per_free_median` | Free cells with 3 or 4 free neighbors / free cells. |
| `open_2x2_per_free_median` | Fully free 2×2 regions / free cells. |
| `articulation_per_free_median` | Articulation cells / free cells. |
| `waits_per_agent_step_median` | Wait actions / agent-step. |
| `proximity_pairs_per_step_median` | Agent pairs at Manhattan distance ≤2 / simulation step. |
| `crossing_events_per_step_median` | Crossing events / simulation step. |
| `rotation_2x2_events_per_step_median` | 2×2 rotation events / simulation step. |
| `bottleneck_throughput_per_step_median` | Moves incident to articulation cells or bridge edges / simulation step. |

Topology ratios are multiplied by 100 for the paper's “per 100 free cells” units. New descriptors and different within-generator statistics cannot be recovered without the omitted raw samples and trajectories.

`assets/generators/` contains the four adaptation-panel programs and eight selected evolutionary candidates (03, 12, 18, 23, 43, 44, 49, 81). Each exposes `entrypoint()` returning a seeded map generator. The figure build executes only A–D, using the repository's lightweight `map_generator_tools/src`; other sources are inspection examples and some require SciPy to execute. `assets/connectivity/` provides four exact 32×32 text maps; `assets/maps/` provides 20 selected fixed-seed images. Validation YAML contains only the four illustrated layouts. Selected submitted SVGs remain editable; reference PNGs are preview artwork, not measured data.
