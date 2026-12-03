# Frozen configuration

The historical loaders read `config.json`, `config_p2.json`, `config_p3_pilot.json`, and `config_p5.json` from the repository root. They remain there byte-for-byte to preserve verified configuration hashes and avoid changing the training implementation. `audit/p5_matrix.json` is also unchanged.

The 75-group allocation used for the research is retained separately, outside this publication candidate, because it is directly derived from PyMETA metadata. A licensed researcher who has that allocation can pass its path to `scripts/rebuild_manifest.py` and verify the resulting private row manifest against its recorded SHA-256.


The frozen tuning-rate selection is preserved unchanged at `audit/p5_tuning_selection.json`.
