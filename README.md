<h1 align="center">MariBench</h1>

<p align="center"><b>Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data</b><br>AAAI-27</p>

<p align="center">
  <a href="https://luhe-research.github.io/">He Lu</a>,
  <a href="https://gongzhiren.github.io/personal-website/">Zhiren Gong</a>,
  <a href="https://fyzhang1.github.io/">Fuyao Zhang</a>,
  Tianbing Xia,
  Yufan Huang,
  <a href="https://sites.google.com/view/wyb">Wei Yang Bryan Lim</a>,
  <a href="https://ranyan.w3spaces.com/">Ran Yan</a>
  <br>Nanyang Technological University
</p>

<p align="center">
  <a href="https://luhe-research.github.io/MariBench/"><img src="https://img.shields.io/badge/Project-Page-1565C0" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.12986"><img src="https://img.shields.io/badge/arXiv-2612.12986-b31b1b" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue" alt="Python 3.9+">
</p>

<p align="center">
  <img src="assets/overview.png" width="400" alt="MariBench overview">
</p>

## Overview

MariBench is the first interactive agent benchmark for maritime operational judgment over raw AIS.
Its 380 cases are drawn from one year of real vessel traffic, with each case spanning up to several days.
The records stay hidden behind callable tools, scoring covers the tool-use process as well as the answer, and three levels separate perception, judgment, and action on the same evidence.

Evaluating 17 models from nine providers, we find the failure lies in judgment, not grounding: grounding accuracy reaches 79% to 100% for most models, yet judgment accuracy stays at 45% to 62%.

The benchmark cases are coming soon.

## Repository layout

```text
.
├── maribench/
│   ├── tools.py        # The nine AIS tools
│   ├── harness.py      # The agent loop: calls the model API, runs tool calls, records the trajectory
│   └── scorer.py       # Level-2 scoring: answer, tool use, over-escalation
├── scripts/
│   ├── run.py          # Run a model on a case file; an interrupted run resumes
│   ├── score_l1.py     # Score Level 1
│   ├── score_l2.py     # Score Level 2 with maribench/scorer.py
│   └── score_l3.py     # Score Level 3
└── assets/
    └── overview.png    # Figure 1 of the paper
```

## Installation

```bash
git clone https://github.com/luhe-research/MariBench.git
cd MariBench
pip install -r requirements.txt
```

## API keys

Keys are read from the environment.

| Variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI models, and any provider with an OpenAI-compatible endpoint |
| `OPENAI_BASE_URL` | The endpoint of that provider (default `https://api.openai.com/v1`) |
| `ANTHROPIC_API_KEY` | Anthropic models (`--provider anthropic`) |

## Running

Place the case files in `data/cases/`, then run a model and score its trajectories.
The commands below run and score Level 2.

```bash
python scripts/run.py --model gpt-5-mini --no-summary --out results/l2_traj.jsonl
python scripts/score_l2.py --trajectories results/l2_traj.jsonl --out results/l2_scored.jsonl
```

Levels 1 and 3 use the same runner with their own case files and scorers:

```bash
python scripts/run.py --model gpt-5-mini --no-summary \
  --cases data/cases/l1_grounding_380.jsonl \
  --out results/l1_traj.jsonl --manifest results/l1_manifest.jsonl
python scripts/score_l1.py --trajectories results/l1_traj.jsonl --out results/l1_scored.jsonl

python scripts/run.py --model gpt-5-mini --no-summary \
  --cases data/cases/l3_decision_280.jsonl \
  --out results/l3_traj.jsonl --manifest results/l3_manifest.jsonl
python scripts/score_l3.py --cases data/cases/l3_decision_280.jsonl \
  --outputs results/l3_traj.jsonl --out results/l3_scored.jsonl
```

## License

The code in this repository is released under the MIT License.

## Citation

If you use MariBench, please cite:

```bibtex
@misc{lu2026maribench,
  title         = {MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data},
  author        = {He Lu and Zhiren Gong and Fuyao Zhang and Tianbing Xia and Yufan Huang and Wei Yang Bryan Lim and Ran Yan},
  year          = {2026},
  eprint        = {2612.12986},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.12986}
}
```
