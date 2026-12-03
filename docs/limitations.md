# Interpretation limits

- **Selection:** Six learning rates were compared with one tuning seed. The chosen rate differs by mode within the tested grid; this does not establish a globally optimal rate or schedule.
- **Variation:** Primary summaries use three fresh confirmation seeds. Means, sample SDs, and paired differences are descriptive; they do not establish statistical equivalence.
- **Data:** The held-out set has seven problem groups. Several error classes have very small support, and most examples of some rare classes come from one problem. Results may differ on other curricula or judge systems.
- **Input length:** 597 of 4,853 eligible held-out code pairs were truncated at the 512-token limit. The impact of alternative truncation was not tested.
- **Budget:** All runs used 6,050 updates. Faster fixed-budget training does not imply faster training to every matched quality level. Last4 needed more updates on average to reach 0.20 and did not reach 0.30.
- **Hardware:** Memory and timing describe the recorded A40, float32, deterministic-CUDA setup. They are not hardware-independent predictions.
- **Scope:** No inference-cost, energy-consumption, or student-learning outcome comparison was measured. Published operational cost records were incomplete provider snapshots; no settled total or per-mode monetary saving is claimed.
- **Analysis:** Exploratory bootstrap and alternative-threshold analyses are not prespecified primary findings. Prediction-collapse outcomes had finite losses, but the logs do not establish a causal explanation.

