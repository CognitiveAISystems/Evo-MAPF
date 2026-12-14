# Source notes

This package selects evidence used in the submitted manuscript and technical appendix. Original measurements were exported to portable CSVs; no missing experimental row was synthesized from a manuscript table. Source filenames below identify the archived exports without depending on their original storage locations.

| Retained evidence | Origin and curation |
| --- | --- |
| Direct and shielded scenario metrics | Final submitted combined-evaluation exports `unshielded_episodes.csv` and `cs_pibt_episodes.csv` (31 July snapshot). Machine/runtime metadata, redundant derived metrics, and storage paths were removed. Scientific scenario and method IDs are retained. |
| Main setting list | The submitted 35-setting Dense Room v2 display schedule (26 July snapshot). Its measurements exactly match the corresponding records in the final combined direct suite. An older main-chart data bundle was excluded because it predates the submitted result values. The main drawing and pointwise bootstrap functions come from the final Dense Room v2 builder. |
| Evolution history and promotions | Frozen `final_july_soc_gap_candidates.csv`, `...events.csv`, and `...promotions.csv`. Storage/run-location fields and redundant wall-clock timestamps were omitted. Program/code IDs, parentage, evaluator outcomes, and verified promotion scores were retained. |
| Reflections and selected programs | Archived generator snapshots and selected candidate/lineage observations for the submitted illustrations. `paper_excerpt` fields are the existing abbreviated figure text; `raw` fields preserve the corresponding selected observations. |
| Adaptation final scores | Original per-run evaluation summaries for the eight complete four-generator recipes. Domain means were read from the city and warehouse measurements, not transcribed from the paper. |
| Checkpoint-selection scores | Original measured checkpoint-sweep summaries for the six complete four-generator recipes, including the combined recipe: 11 measurements per run. Partial sweeps and additional recipes were excluded. Archived checkpoint means are stored to six decimal places. |
| Generator descriptors | Submitted 84-program collection exports `map_descriptors_per_candidate.csv` and `trajectory_descriptors_per_candidate.csv`. Only identifiers, grouping, sample counts, and the descriptors used in the appendix were retained. |
| Protocol facts | Submitted data-partition and adaptation-setting tables, kept separately in `protocol.json`. These describe the study; they are not claimed as newly measured results. |
| Plotting | Selected aggregation and drawing functions from the final submitted chart and appendix builders. Filesystem loaders were replaced with local curated-input loaders; alternate layouts and historical study orchestration were excluded. |
| Artwork | Selected submitted figure sources and fixed-seed assets. Reference PNGs are resized previews with incidental image metadata removed. SVGs retain editable vector content. |

## Archived discrepancies

- **Aggregate CSR interval:** the paper prints +8.9 percentage points, 95% setting-bootstrap interval [3.9, 14.8]. The exact random seed for that aggregate calculation was not archived with the available inputs. The builder preserves the documented 10,000 equal-weight paired-setting resamples and explicitly uses the final pointwise plotting seed, 20260731. It obtains +8.9286 pp with [3.8393, 14.7321], or [3.8, 14.7] at one decimal place. This small Monte Carlo difference is retained transparently; the seed was not searched to reproduce the printed endpoints. The pointwise final appendix confidence intervals do reproduce their archived numerical exports.
- **Adaptation row label:** the manuscript's “Freeze action heads” row corresponds to archived training mode `heads_only`. That implementation freezes the model and then enables the action/message heads and related message parameters (`LC-MAPF/lc_mapf/training_regularization.py`, `apply_freeze_policy`). Thus the published label does not describe which parameters were actually trained. The measured row is preserved under `freeze_heads` with this explicit mapping; it should not be interpreted as an experiment with frozen heads. This study recipe is not the released combined adaptation recipe.
- **Printed rounding:** the retained final-score measurements give 12,313.0571 warehouse SoC for KL 0.03, while the submitted table prints 12,313.0. Reaggregation keeps the measured value rather than adjusting it to the typeset cell. The other displayed adaptation scores agree at the paper's precision.
- **Evolution plot boundary:** the submitted trajectory and genealogy display candidates 1–83. The frozen collection includes candidate 84, which did not fine-tune or promote a policy. The builders preserve that published display window while the history and collection tables retain all 84 candidates.

These limitations concern archived presentation details. The compact package does not establish independent training-run replication or recover the omitted raw demonstrations and trajectories. It can recompute the reported summaries and selected figures from the supplied measured records.

## Attribution

See the [source credits and licenses](../THIRD_PARTY_NOTICES.md) for the method implementation and its dependencies.

Validation examples are the submitted cropped Berlin layouts from the [MovingAI benchmarks](https://movingai.com/benchmarks/grids.html) and procedural warehouse layouts distributed with the submitted POGEMA Toolbox configuration. The layout data are benchmark-derived material; the project license does not replace upstream benchmark terms. No new ownership of MovingAI maps is asserted. Procedural images and selected generator sources are from the frozen Evo-MAPF collection. The standalone plotting code uses these assets only to rebuild the selected illustrations.

[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) Regular and Bold are bundled with the original [SIL Open Font License](assets/fonts/OFL.txt). Existing copyright and license notices are retained. The final Evo-MAPF checkpoint is included at [`weights/evomapf.pt`](../weights/evomapf.pt), outside this evidence directory. The initial LC-MAPF checkpoint comes from the verified upstream source in [Run evolution](../README.md#run-evolution).
