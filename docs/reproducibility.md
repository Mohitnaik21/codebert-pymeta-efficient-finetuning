# Reproducibility guide

## What this repository reproduces directly

With Python and `matplotlib==3.10.8`, run:

```bash
python scripts/verify_public_results.py
python scripts/summarize_results.py
python scripts/plot_results.py
```

These commands check and summarize the published aggregate tables and regenerate all seven SVG and 240-dpi PNG figures. They do not need raw PyMETA records, CodeBERT weights, a GPU, Runpod, or saved individual predictions. The figure script fixes the mode order, palette, source files, dimensions, and SVG hash salt. Binary PNG hashes can vary across rendering-library or font versions, so use the pinned plotting dependency for byte-level comparisons.

The public CSVs include 18 tuning summaries, nine confirmation summaries, 1,755 aggregate validation events (65 × 27), and prespecified target outcomes. Granular class-count and confusion-cell exports remain in the private research evidence. `results/provenance.json` records the original source revision and hashes of the private frozen inputs. The three corrected public tuning status fields are named there. The original registry and original CSV have not been changed.

## Synthetic CPU checks

Create and activate a Python 3.12 virtual environment as shown in the README. Install the training dependencies, run `python -m pip install -e .`, then run `python -m unittest discover -s tests -q`. Tests that require the private row-level manifest or raw dataset skip when those files are absent. GitHub Actions uses only synthetic CPU tests and public aggregate evidence. It never fetches PyMETA, CodeBERT weights, or GPU resources.

## Reproducing data preparation

Obtain the four pinned PyMETA files under their [CC BY-NC 4.0 terms](https://huggingface.co/datasets/CircleCat/pymeta). `config.json` records exact source revisions and SHA-256 values. `python -m pymeta_phase1.pipeline download` retrieves the pinned inputs. `python scripts/rebuild_manifest.py --raw-dir data/raw --group-assignment /path/to/approved_group_assignment.json` reconstructs the row-level approved manifest from the group assignment. The script checks all raw hashes, group coverage, eligible counts, and the approved manifest hash `91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc`. The output is local and ignored. The group allocation file is retained separately for rights review; supply its path through `--group-assignment`.

## Reproducing training or protected test metrics

The exact training source revision was `e1773e2de892b73253d8177883e1bebe8e42ed32`; the protected evaluator's transferred source revision was `5561740103e83bcb82b59ec7a82699b49f44e0a3`. The public code preserves the core pipeline but omits private identifiers and evidence. Repeating the experiment requires the licensed dataset, pinned CodeBERT files, CUDA hardware, seeds, settings, and enough time and storage. Numerical outcomes and GPU measurements may differ across hardware or software environments.

The public repository **cannot independently recalculate the nine held-out scores from per-record targets and predictions**, because those files are deliberately private. Nor can it rerun the nine selected checkpoints without the private weight files. The original research archive retains their hashes and the protected evaluation evidence. Public aggregate checks establish internal consistency of the exported summaries, not a new independent inference run.

