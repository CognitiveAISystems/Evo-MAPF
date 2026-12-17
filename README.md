<h1 align="center">Evo-MAPF</h1>

<p align="center"><strong>Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20811"><img src="https://img.shields.io/badge/arXiv-2612.20811-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv:2612.20811"></a>
  <a href="https://cognitiveaisystems.github.io/Evo-MAPF/"><img src="https://img.shields.io/badge/Project%20Page-5B25BD" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/Square596/Evo-MAPF"><img src="https://img.shields.io/badge/Dataset-555555?logo=huggingface&amp;logoColor=FFD21E" alt="Dataset"></a>
  <a href="weights/evomapf.pt"><img src="https://img.shields.io/badge/Weights-EE4C2C?logo=pytorch&amp;logoColor=white" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-007ec6" alt="MIT license"></a>
</p>

Evo-MAPF evolves Python programs that generate training maps. When LaCAM3 can solve scenarios that the current LC-MAPF policy finds difficult, its demonstrations help train the next policy. We select the checkpoint with the lowest validation sum of costs (SoC) and adopt it if it improves on the current policy by more than 100 SoC units. The search uses the results to propose new generators.

![Evo-MAPF evolves scenario generators, collects expert demonstrations, and updates the policy](assets/method.png)

## Evaluate the released policy

From the repository root on x86-64 Linux, use Python 3.12, [uv](https://docs.astral.sh/uv/), Git, curl, tar, CMake, GNU Make, and GCC with C++17 and OpenMP. To build LaCAM3 and try the included `weights/evomapf.pt` on two small scenarios, run the following commands.

```bash
uv sync --frozen
bash scripts/build_lacam.sh
uv run --frozen python scripts/evaluate.py --suite smoke --device cpu
```

For the paper benchmark (35 settings, 32 scenarios per setting), run all 1,120 scenarios on a CUDA device.

```bash
uv run --frozen python scripts/evaluate.py --suite paper --device cuda:0
```

The policy acts directly in POGEMA without shielding. Complete success means every agent reaches its goal within the horizon. Relative SoC is the mean of the per-scenario ratio `policy SoC / LaCAM3 SoC` over scenarios both solve. A plotted setting needs one joint success, and a setting needs 16 to enter the aggregate. Episode and per-setting results are written to `episodes.csv` and `summary.csv` under `outputs/<suite>-<timestamp>/`.

![Complete success and relative cost across the paper benchmark](assets/results.png)

*Across 1,120 scenarios, complete success rose from 86.8% with LC-MAPF to 95.7% with Evo-MAPF. Evo-MAPF improved in 14 settings and tied in 21.* [Figure data and build instructions](https://github.com/CognitiveAISystems/Evo-MAPF/tree/paper-evidence/paper_artifacts)

## Run evolution

Start from the upstream 800k-step LC-MAPF checkpoint and generate the maze, house, and random replay data used during fine-tuning. The generator writes all three families under `data/`.

```bash
curl -fL https://huggingface.co/aandreychuk/MAPF-GPT/resolve/10f44efa34952f2e569d172c4fcd59462f866669/LC-MAPF-3M.pt -o weights/lc_mapf.pt
uv run --frozen python scripts/generate_base_data.py
```

For precomputed replay, you can skip local generation and download the three families from the [upstream LC-MAPF dataset](https://huggingface.co/datasets/aandreychuk/LC-MAPF). Allow about 446 GB for the full download.

```bash
uv run --frozen hf download aandreychuk/LC-MAPF --repo-type dataset --include '*.arrow' --local-dir data
```

Copy `.env.example` to `.env` and enter your API key. The paper profile uses OpenRouter. You can set `OPENAI_BASE_URL` and `EVOMAPF_MODEL` for another OpenAI-compatible endpoint. Evolution executes the generated Python programs with your account’s permissions.

```bash
set -a
source .env
set +a
uv run --frozen python scripts/run_local.py check --config configs/paper.yaml
uv run --frozen python scripts/run_local.py start --config configs/paper.yaml
```

The paper profile trains on four CUDA GPUs and validates on GPU 0. Set GPU IDs and CPU worker counts for your machine in the [paper configuration](configs/paper.yaml). Each run writes its candidates, validation results, and selected policy under `runs/<run-id>/`.

To add a seed generator, put a Python file in `problems/evomapf/initial_programs/` and list it under `search.initial_program_files` in a copy of the configuration. Its `entrypoint()` returns a function that takes a seed, width, and height and produces a deterministic map as newline-separated rows of `.` (free) and `#` (obstacle). [Example generator](problems/evomapf/initial_programs/random_generator.py)

## Citation

```bibtex
@misc{pshenitsyn2026learninglearnscenarioevolution,
  title = {Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding},
  author = {Artem Pshenitsyn and Anton Andreychuk and Konstantin Yakovlev and Aleksandr Panov and Alexey Skrynnik},
  year = {2026},
  eprint = {2612.20811},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.20811}
}
```

We thank the LC-MAPF authors for the starting policy and the SkyDiscover team for EvoX. Our benchmark uses POGEMA and POGEMA Toolbox, scenario generators from H-MAGAT, and LaCAM3 as the expert. [Source credits and licenses](THIRD_PARTY_NOTICES.md)
