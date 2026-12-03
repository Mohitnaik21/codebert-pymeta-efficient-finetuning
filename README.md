# Efficient CodeBERT fine-tuning for programming error classification

How much training memory and computation can be saved by updating only the last layers of a code model, and what happens to classification quality? This independent research project compares full CodeBERT fine-tuning with updating only its final four or final two encoder layers on PyMETA's 14-category task: No Error and 13 error categories.

The code implements data checks, paired-code tokenization, selective freezing, deterministic training, checkpoint recovery, fixed-class evaluation, and GPU timing. The public results are **aggregate exports** from a completed experiment. Raw student submissions, individual predictions, and model weights are not in this repository.

## Main findings

| Mode | Trainable parameters | Mean held-out test macro F1 | Mean test accuracy | Peak allocated training memory | Synchronized compute/update | Training duration for 6,050 updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 124.66 million | **0.3229** | 0.5882 | 4.43 GiB | 0.648 s | 94.5 min |
| Last4 | 28.95 million | 0.2932 | 0.4884 | 1.70 GiB | 0.353 s | 64.4 min |
| Last2 | 14.78 million | 0.2488 | 0.4664 | 1.13 GiB | 0.282 s | 56.9 min |

These are means across **three fresh confirmation seeds** on NVIDIA A40 GPUs. At this fixed update budget, Last4 reduced mean peak allocated training memory by about 62% and synchronized compute per update by about 45%, but its mean held-out macro F1 was lower by 0.0297 absolute. The results do **not** establish equivalent classification performance.

![Three-seed held-out macro F1 comparison](figures/test_macro_f1.svg)

![Training memory and computation per update](figures/memory_compute.svg)

The [memory–performance trade-off](figures/memory_performance.svg) and other measured results appear in the [results](docs/results.md).

## Research contribution

This investigation measured the resource saving from freezing earlier layers alongside the resulting classification trade-off. It also showed why faster updates alone do not establish faster learning: attaining a shared validation score depends on the number of updates and evaluations needed.

## Fine-tuning configurations

CodeBERT-base has 12 encoder layers, numbered 0–11. **Full** updates every model parameter, including embeddings, all 12 encoder layers, and the classifier. **Last4** updates layers 8–11 and the classifier. **Last2** updates layers 10–11 and the classifier. In both selective modes, embeddings and earlier encoder layers are frozen; dropout remains active. All modes share the same data, training loop, metric, and update budget.

## Experimental methodology

The experiment used the pinned `microsoft/codebert-base` model and tokenizer revision `3b0952feddeffad0063f274080e3c23d75e7eb39`. The model reads only a pair of code strings: a student's submission and the reference solution. Tokenization preserves source whitespace, uses paired `longest_first` truncation, and caps inputs at 512 tokens. Labels use PyMETA's Task C taxonomy: one No Error category and 13 error categories.

The approved problem-disjoint split keeps every underlying exercise in one subset. Seven documented records were excluded under the frozen quality policy, leaving **38,877 training, 4,909 validation, and 4,853 held-out test records**. The split assigns 75 problem groups (60 train, 7 validation, 8 test). After exclusions, 73 groups contain eligible examples (59, 7, and 7 respectively); one assigned training group and one assigned test group contain only excluded records. The original PyMETA files and the separately retained group allocation are required for data-level reproduction; the group allocation is not part of this public candidate.

Training used micro-batch 8, four accumulated micro-batches (effective batch 32), AdamW with weight decay 0.01, linear learning-rate decay with no warmup, float32, TF32 disabled, and deterministic CUDA settings. Each run had exactly **6,050 optimizer updates** and **65 scheduled validation evaluations**. The primary score is macro F1 across all 14 fixed class IDs, with zero division set to zero.

The **tuning stage** tested six learning rates per mode using one seed (18 runs). The best validation rate was frozen independently for each mode: Full `2e-5`, Last4 `5e-5`, Last2 `2e-4`. The **confirmation stage** used three new seeds per selected configuration (nine runs). The best checkpoint for each run was selected by validation macro F1 before the **protected held-out test** was evaluated once at each of those nine checkpoints. Tuning scores are not included in confirmation means.

## Interpretation

Individual updates were faster for the selective modes. That did not consistently produce faster attainment of the **same validation performance**. At validation macro F1 of 0.20, Last4 needed about 50% more updates on average than Full; it reached that level sooner in two paired seeds and later in one. Only Full reached 0.30 within the budget. Five tuning runs ended with finite losses but predicted only the majority class at final validation. These observations do not identify a cause for the collapse.

The fixed-budget timing and memory differences are measured training costs, not inference, energy, or educational-outcome results. See [detailed results](docs/results.md) and [limitations](docs/limitations.md).

## Installation and use

Python 3.12 is recommended for reproducing the original environment. The figures and aggregate checks need no GPU, model weights, or PyMETA files:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-plot.txt
python scripts/verify_public_results.py
python scripts/summarize_results.py
python scripts/plot_results.py
```

On Windows PowerShell, replace the first two commands with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Use an installed Python 3.12 runtime.

To run the synthetic CPU tests, install the pinned training packages first. On Linux, PyTorch provides a separate [CPU wheel index](https://pytorch.org/get-started/previous-versions/):

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python -m pip install -e .
python -m unittest discover -s tests -q
```

A licensed PyMETA download can be verified against [config.json](config.json) and used to reconstruct the approved local manifest:

```bash
python -m pymeta_phase1.pipeline download
python scripts/rebuild_manifest.py --raw-dir data/raw --group-assignment /path/to/approved_group_assignment.json
```

The separately retained group assignment is required for reconstruction. The script refuses to write a manifest unless all four raw-file hashes, eligible counts, and the final approved manifest hash match. Its output remains ignored locally. Full scientific training additionally requires the pinned CodeBERT files, an appropriate CUDA environment, and explicit computational resources; see [reproducibility](docs/reproducibility.md). No public command downloads weights or starts a GPU merely to redraw figures.

## Repository structure

- `src/pymeta_phase1/`: data, metrics, tokenization, training, checkpointing, and evaluation code. The historical import name is retained to avoid changing verified interfaces.
- `config*.json`, `configs/`, `audit/p5_matrix.json`: frozen source revisions and settings; the group allocation is retained separately.
- `results/`: safe run-level and aggregate exports, including all 27 validation curves.
- `scripts/`: local manifest reconstruction, public result checks, and deterministic plotting.
- `tests/`: synthetic CPU checks; private-data tests skip when their inputs are absent.
- `figures/`: seven SVG and seven 240-dpi PNG figures generated from the public CSVs.
- `docs/`: method, detailed results, limitations, and reproduction boundaries.

## Limitations and references

Only one seed selected learning rates, three fresh seeds measured confirmation outcomes, and the held-out test contains seven problem groups with rare classes. There were 597 truncated held-out code pairs. Timing is specific to the recorded A40 setup and a fixed update budget; these results are descriptive, not evidence of statistical equivalence. See [limitations](docs/limitations.md).

- [PyMETA dataset](https://huggingface.co/datasets/CircleCat/pymeta), pinned revision `db66bd04916cdbefee9ad66774b4598e5f2a3ba0`; [upstream paper and taxonomy](https://github.com/Circle-Cat/pymeta), pinned documentation revision `5e915fcc3ff0b01526086fe0b343540434273532`.
- [CodeBERT model and paper](https://huggingface.co/microsoft/codebert-base), pinned model revision above.
- [Data and model terms](DATA_AND_MODEL.md), [derived-material notice](DATA_LICENSE_NOTICE.md), and [software citation](CITATION.cff). The original result figures were calculated from licensed PyMETA records; the attribution and license boundary are explained in the notice.

This is an independent research software portfolio, not a peer-reviewed publication.

