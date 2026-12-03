# Methodology

## Question and inputs

The comparison asks whether freezing earlier CodeBERT layers reduces training resources while retaining programming error classification quality. The task has 14 fixed PyMETA Task C categories: No Error and 13 error categories. The only model features are `studentAnswer` and `exceptedAnswer`; labels, judge status, error messages, tracebacks, and identifiers are excluded from model inputs. Meaningful code whitespace is preserved. The paired tokenizer uses `longest_first` truncation to 512 tokens.

## Population and isolation

The frozen problem-disjoint split assigns all submissions for an underlying exercise to one subset. After the seven approved exclusions, counts are 38,877 training, 4,909 validation, and 4,853 held-out test examples. Group overlap is zero. The split assigns 75 groups (60 train, 7 validation, 8 test); after exclusions, 73 groups contain eligible examples (59, 7, 7). One assigned training group and one assigned test group contain only excluded records, so seven test groups contain eligible examples. The approved manifest SHA-256 is `91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc`. It can be generated locally from licensed source records and the separately retained group allocation using `scripts/rebuild_manifest.py`; neither input is distributed here.

## Model and optimization

All three modes use `microsoft/codebert-base` at pinned revision `3b0952feddeffad0063f274080e3c23d75e7eb39`. Full trains every model parameter, including embeddings, all 12 encoder layers, and the classifier. Last4 trains layers 8–11 plus classifier. Last2 trains layers 10–11 plus classifier. Earlier layers and embeddings are frozen in the selective modes; dropout remains active.

Each run independently initializes from the pretrained model. Training uses micro-batch 8, gradient accumulation 4, effective batch 32, AdamW with 0.01 weight decay, a 6,050-update linear scheduler, no warmup, float32, TF32 off, and deterministic CUDA with `CUBLAS_WORKSPACE_CONFIG=:16:8`. There are 65 scheduled validations per 6,050-update run. The GPU measurements were recorded on NVIDIA A40 hardware with PyTorch 2.9.1+cu128, Transformers 4.57.6, tokenizers 0.22.2, Python 3.12.3, and driver 595.112.07.

## Selection and evaluation

The 18-run tuning grid crosses three modes with learning rates `1e-5`, `2e-5`, `5e-5`, `1e-4`, `2e-4`, and `4e-4` at seed 20261123. Each mode's best learning rate uses validation macro F1 rounded to six decimals, with the lower rate breaking a tie. The winning rates are Full `2e-5`, Last4 `5e-5`, and Last2 `2e-4`.

Nine confirmation runs use fresh seeds 20261124–20261126. Each run retains its highest exact validation macro F1 checkpoint, with the earliest update breaking an exact tie. The nine selected checkpoints were frozen before protected test access. The held-out evaluation ran once per selected confirmation checkpoint; tuning checkpoints were not tested. Accuracy and macro F1 use all 14 fixed classes, with zero division set to zero.

## Timing definitions

Synchronized compute per update excludes data fetching and collation. Committed-history elapsed includes data, training, validation, and valid-path checkpoint overhead. Operational runtime also includes interruption or replay overhead, if any; the nine confirmation runs had none. Time to target ends when the first *scheduled validation evaluation* reaching the threshold finishes and includes preceding overhead. The prespecified targets are 0.20, 0.30, 0.40, and 0.50. An unreached target stays unreached; a median is descriptive among reaching seeds only when at least two reach it.

