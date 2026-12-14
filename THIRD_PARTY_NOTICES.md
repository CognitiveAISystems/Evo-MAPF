# Third-party notices

## SkyDiscover

Evo-MAPF uses a modified copy of [SkyDiscover/EvoX at `fa8d757`](https://github.com/skydiscover-ai/skydiscover/tree/fa8d757f2e7608910277bfeb5e09e287f2f086b1). The changes connect search to policy evaluation and add candidate and lineage reflection, inspired by [GigaEvo](https://github.com/AIRI-Institute/gigaevo-core). Modified files carry change notices. [Apache License 2.0](skydiscover/LICENSE)

## LC-MAPF

Evo-MAPF adapts the [LC-MAPF](https://github.com/CognitiveAISystems/LC-MAPF) policy and expert-data pipeline for fine-tuning with behavioral cloning, KL regularization, and validation-based checkpoint selection. The original authors are Valeriy Vyaltsev, Anton Andreychuk, Alsu Sagirova, and Alexey Skrynnik. The [upstream copyright and MIT license](https://github.com/CognitiveAISystems/LC-MAPF/blob/f794cfb5be74057a0f43d35e078dea9c6ae98d0a/LICENSE) are retained in [LC-MAPF/LICENSE](LC-MAPF/LICENSE).

## LaCAM3

Both builds use [LaCAM3](https://github.com/Kei18/lacam3) by the National Institute of Advanced Industrial Science and Technology (AIST), through the H-MAGAT integration. The original MIT license is retained at `scripts/lacam_patches/LICENSE-LaCAM3`.

## POGEMA and POGEMA Toolbox

Simulation and evaluation use [POGEMA at `86c1352`](https://github.com/Cognitive-AI-Systems/pogema/tree/86c1352e3d27240f84083e7644c016ccc19f4517) and [POGEMA Toolbox at `2bbe777`](https://github.com/Cognitive-AI-Systems/pogema-toolbox/tree/2bbe777ea74675d75cef9c4c689457dce47ec3bb). Both are installed under their upstream licenses.

## H-MAGAT-derived evaluation

The build fetches the test scenario generator and the in-memory LaCAM3 integration from [H-MAGAT revision `f664ae8`](https://github.com/proroklab/hmagat/tree/f664ae816c7f926606c2b22eef2cb8d92878acf3). The training build uses the LC-MAPF wrapper and solver settings. The evaluation build applies the POGEMA compatibility fix and bounds the preprocessing worker pool. Both patches are in `scripts/lacam_patches/`. The Prorok Lab MIT notice is retained at `scripts/lacam_patches/LICENSE-H-MAGAT`.

## Moving AI benchmarks

The `ost003d.map` layout comes from the [Moving AI Dragon Age: Origins benchmarks](https://movingai.com/benchmarks/dao/), contributed by Nathan R. Sturtevant and BioWare. The archive source is recorded in `scripts/benchmark/configs/protocol.json`. The city validation layouts are cropped Moving AI benchmark maps. The [Moving AI benchmark collection](https://movingai.com/benchmarks/grids.html) is available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). The [original Dragon Age dataset record](https://digitalcommons.du.edu/gridmaps2D/1/) documents BioWare’s permission to distribute the maps as benchmarks.

## Map generator tools

The bundled `map_generator_tools/` package contains reusable map-construction utilities used by initial and generated programs and is distributed under the [project license](LICENSE).

