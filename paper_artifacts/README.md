# Submitted-paper evidence

Compact supporting evidence for **Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding**. This collection covers the submitted manuscript and technical appendix, using the frozen 84-candidate search. It contains measured summaries, selected generator sources, fixed-seed illustrations, and the plotting code used for the paper. The builder retains the submitted method artwork. The repository README shows the revised paper v2 overview.

## Build on CPU

From the repository root:

```bash
uv run --project paper_artifacts python build.py
```

The independent plotting environment uses Python 3.12 and the pinned packages in [`pyproject.toml`](pyproject.toml) and `uv.lock`. `uv` can install Python if needed. No training installation, compiled solver, GPU, model download, or API credential is required. A normal laptop or server with roughly 2 GB of free RAM is sufficient; allow a few minutes for plotting. The first invocation downloads the plotting dependencies.

Outputs go to ignored `paper_artifacts/build/figures/` (PNG/PDF/SVG where supported) and `paper_artifacts/build/tables/` (CSV and readable Markdown). An optional destination is accepted with `--output-dir /path/to/output`. Running the command again overwrites matching outputs.

## Manuscript map

Names below follow the manuscript's figure/table labels so they remain unambiguous across pagination changes. Paths are relative to `paper_artifacts/`. Every numerical table is rebuilt from the inputs listed; `data/protocol.json` contains stated protocol facts rather than empirical measurements.

| Figure or table | Curated input | Builder / output stem |
| --- | --- | --- |
| Graphical abstract; method overview | `reference/visual_abstract.png`, `reference/method3.png` | `build.py:examples` copies composed artwork as `graphical_abstract`, `method` |
| Main test results (`fig:test-results`) | `data/evaluation/appendix_direct.csv` filtered by `main_settings.csv` | `plotting/main_results.py`, `appendix_results.py` → `main_results`, `main_points` |
| Evolution trajectory (`fig:evolution-trajectory`) | `data/evolution/`, six promotion-map images | `plotting/evolution.py`, `evolution_style.py` → `evolution_trajectory`, `evolution_summary` |
| Generator gallery (`fig:appendix-generator-gallery`) | Six fixed-seed promoted-generator images | `build.py:examples` → `generator_gallery` |
| Generator evolution; semantic memory | Selected map images and reflection excerpts | `plotting/appendix_examples.py` → `appendix_generator_evolution`, `appendix_semantic_memory` |
| Genealogy (`fig:appendix-genealogy`) | Candidate parents, promotions, reflections | `plotting/lineage.py`, `lineage_helpers.py` → `appendix_lineage` |
| Connectivity examples | Four text maps from candidate 49 | `plotting/appendix_examples.py` → `appendix_connectivity_examples` |
| Validation layouts | Four map layouts in `assets/validation/` | `plotting/appendix_examples.py` → `appendix_validation_layouts` |
| Four-generator adaptation panel | `assets/generators/dataset_{a,b,c,d}.py`, seed 0 | `plotting/appendix_examples.py` → `appendix_ablation_generators` |
| Direct and CS-PIBT appendix results | `data/evaluation/appendix_{direct,shielded}.csv`, availability | `plotting/appendix_results.py` → `appendix_combined_{unshielded,cs_pibt}`, corresponding point tables |
| Data partitions; adaptation settings | `data/protocol.json` | `build.py:main` → `data_partitions`, `adaptation_settings` |
| Final-checkpoint adaptation study | `data/adaptation/final_summaries.csv` | `build.py:adaptation` → `adaptation_final` |
| Validation-selected adaptation study | `data/adaptation/checkpoint_summaries.csv` | `build.py:adaptation` → `adaptation_selected`, `selected_checkpoints`, `checkpoint_selection_gains` |
| Test schedule; shielding effect | Per-scenario evaluation inputs | `build.py:evaluation` → `test_schedule`, `shielding_effect` |
| Generator collection; outcome descriptors | Candidate history and `data/generator_analysis/` | `build.py:generator_analysis` → `generator_collection`, `generator_descriptors` |

Additional `aggregate_completion`, `main_comparison`, `main_completion_difference`, and `common_support_cost` tables support the numerical comparisons in the text. [`reference/`](reference/) holds the selected submitted artwork at preview resolution; it is never used to reconstruct numerical measurements. These previews preserve the submitted compositing, including the main chart's decorative map insets; its numerical builder redraws the curves. Editable submitted appendix illustrations are in [`assets/illustrations/`](assets/illustrations/); numerical charts are regenerated from code.

## Interpretation and sources

See the [data dictionary and aggregation rules](DATA.md) for columns, units, sample counts, pairing, and bootstrap details. [Source notes](SOURCES.md) identify the measured exports and the few discrepancies or missing details in the archived submission materials. These include the unavailable aggregate-bootstrap seed and a misleading adaptation-row label in the manuscript; the measured records are preserved explicitly.

The inputs support reaggregation, confidence intervals, checkpoint selection, lineage analysis, and the selected figures on CPU. Repeating policy rollouts, training, or extracting new trajectory descriptors requires artifacts omitted from this collection. Raw trajectories, demonstration corpora, operational logs, later studies, and additional checkpoints are excluded. The final policy is included at [`weights/evomapf.pt`](../weights/evomapf.pt); obtain the initial LC-MAPF policy from the verified upstream source in [Run evolution](../README.md#run-evolution).

Project code and original artwork follow the repository [license](../LICENSE). Upstream code and benchmark attribution are retained in [third-party notices](../THIRD_PARTY_NOTICES.md); the bundled JetBrains Mono fonts retain their [SIL Open Font License](assets/fonts/OFL.txt). See [source notes](SOURCES.md#attribution) for the map and figure sources.
