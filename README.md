# LexFlip

Tools for evaluating legal meaning preservation in French sentence pairs.
LexFlip generates controlled edits to statutory clauses and compares metric
scores across original sentences, edited sentences, and unrelated controls.
The repository includes data loaders, baseline metrics, model training,
LLM judges, expert-audit tools, and cached experiment results.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Data processing, metrics, training, experiments, and audit utilities |
| `src/cluster/` | GPU training and judge-serving helpers |
| `data/` | FrJUDGE sentence pairs, pseudonymised annotations, and reference statutes |
| `audit/` | Expert-audit interface, workbook, labels, and item keys |
| `results/` | Experiment outputs, metric caches, judge responses, and logs |

## Setup

Create a Python environment and install the packages used by the pipeline:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy torch transformers sentence-transformers scikit-learn scipy statsmodels krippendorff matplotlib openpyxl
```

Neural metrics download their pretrained models on first use. Training supports
CPU, Apple MPS, and CUDA; runtime depends on the model and hardware.

## Run experiments

Run the experiment scripts from `src/`:

```bash
cd src
python3 exp1_ceiling.py       # Annotator agreement and human reliability
python3 exp2_baselines.py     # Surface and neural baseline metrics
./run_all_exp3.sh             # Grouped and random-split training grids
python3 exp4_challenge.py     # LexFlip diagnostic
python3 exp5_llm_judge.py     # Prompted judge evaluation
python3 exp5b_replication.py  # Independent judge replication
python3 exp6_hybrid.py        # Combine cached judge and NLI scores
python3 exp7_deepseek_panel.py # Model and prompt comparisons
python3 exp8_specificity.py   # Meaning-preserving controls
python3 exp9_revision_stats.py # Additional statistical analyses
python3 exp10_judge_controls.py # Judge controls
python3 exp11_aug_inflation.py # Augmentation analysis
python3 exp12_audit_conditioned.py # Analysis conditioned on expert labels
```

Later experiments consume outputs and caches from earlier stages. Existing
results are included for inspection and reuse. The audit-conditioned analysis
uses cached scores and `audit/expert_labels.json` without running models.

The training grid runs one process per configuration and seed and skips results
already saved in its output JSON. To run only the document-grouped grid:

```bash
CONFIGS='JudgeBERT (repro)|JudgeBERT-DA (repro)|JudgeBERT-DA+LexFlip' \
GROUPED=1 TAG=_grouped ./run_exp3_grid.sh
```

`METRICS_DEVICE=cpu` pins the metric zoo to CPU in `exp2` and `exp4`.
Apple MPS runs are not bitwise deterministic; compare results across seeds.

## LLM judges

Copy `.env.example` to `.env` at the repository root and set
`DEEPSEEK_API_KEY` to enable the DeepSeek judge. Keep credentials in `.env`,
which is ignored by Git. The baseline and challenge scripts skip the judge
when no key is available; `SKIP_JUDGE=1` disables it explicitly.

Responses are cached in `results/llm_cache/`. New requests use the configured
provider account and may incur charges. `JUDGE_BUDGET_USD` controls the run's
estimated spending limit. `JUDGE_MODEL`, `JUDGE_K`, `JUDGE_TEMP`, and
`JUDGE_WORKERS` configure the model, sample count, temperature, and concurrency.

## Core modules

| Module | Purpose |
| --- | --- |
| `data.py`, `splits.py` | Load annotated pairs and create random or document-grouped splits |
| `augment.py`, `probes.py`, `specificity.py` | Build diagnostic edits and controls |
| `features.py`, `metrics_zoo.py` | Surface features, embedding metrics, BERTScore, and NLI |
| `model.py`, `train.py` | Train and evaluate meaning-preservation regressors |
| `stats_utils.py` | Agreement coefficients, confidence intervals, and statistical comparisons |
| `llm_judge.py` | Prompted scoring, response caching, and budget tracking |
| `make_audit_sheet.py`, `extend_audit.py`, `audit_results.py` | Prepare and score expert audits |
| `pseudonymise_frjudge.py` | Replace annotator names with stable pseudonyms and coarsen timestamps |

## Data and licensing

FrJUDGE annotations use pseudonyms A–E. Run `src/pseudonymise_frjudge.py`
before redistributing a reconstruction from the upstream raw export.
LexFlip perturbations intentionally change the meaning of statutory text and
are evaluation examples, not statements of the law.

Code is licensed under [MIT](LICENSE). Dataset, audit, and result licensing
and attribution are documented in [DATA_LICENSE.md](DATA_LICENSE.md).
