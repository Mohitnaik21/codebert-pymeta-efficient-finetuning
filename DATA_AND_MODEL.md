# Data, model, and licensing boundaries

## Original implementation

The project owner confirmed **Mohit Naik** as the software citation and copyright name, confirmed ownership of the original implementation, and authorized offering that original code under the repository's [MIT license](LICENSE). MIT applies only to code and documentation for which the owner holds rights. It does not relicense PyMETA data or derived material, CodeBERT model files, or third-party dependencies. The repository is an independent research portfolio, not a peer-reviewed publication.

## PyMETA data and derived material

The PyMETA dataset is published by CircleCat under [CC BY-NC 4.0](https://github.com/Circle-Cat/pymeta/blob/main/LICENSE) ([license summary](https://creativecommons.org/licenses/by-nc/4.0/)). Its source is [CircleCat/pymeta](https://huggingface.co/datasets/CircleCat/pymeta) at pinned revision `db66bd04916cdbefee9ad66774b4598e5f2a3ba0`; the grouping documentation revision used in this study is `5e915fcc3ff0b01526086fe0b343540434273532`. The full attribution and change description are in [DATA_LICENSE_NOTICE.md](DATA_LICENSE_NOTICE.md).

This repository retains independently calculated aggregate performance and resource measurements, plus original visualizations of those results. It contains no raw submissions, row-level manifest, per-record predictions or targets, or logits. The 75-group allocation was extracted from the dataset's question grouping metadata and is retained separately outside the staged publication tree while redistribution permission is reviewed. Granular class-count exports and the group allocation are excluded from this publication tree because their redistribution rights have not been established. The owner intends this as a freely accessible, non-selling research portfolio and educational demonstration. Raw records, the group allocation, individual outputs, and granular class-count exports are withheld. The aggregate research measurements and original visualizations are accompanied by source attribution and the derived-material notice.

## CodeBERT

The model and tokenizer source is [microsoft/codebert-base](https://huggingface.co/microsoft/codebert-base) at revision `3b0952feddeffad0063f274080e3c23d75e7eb39`. The [Microsoft CodeBERT implementation repository](https://github.com/microsoft/CodeBERT/blob/master/LICENSE) is MIT-licensed. The pinned model card does not itself specify a separate weight license. No pretrained or fine-tuned weights are distributed here.

## Citations

- **Current upstream PyMETA paper:** Ziqi Tang, Chuyue Li, Jingyi Wang, Yu Wu, Kazuma Hashimoto, and Lingyu Gao, *PyMETA: Evaluating Student Code Diagnosis on and Beyond the First Execution Error*, NeurIPS 2026 Trust-AI-Eval Workshop. See the [official upstream BibTeX](https://github.com/Circle-Cat/pymeta#citation) and [paper](https://openreview.net/forum?id=Fz4nqncIlh).
The official upstream BibTeX entry is:

```bibtex
@inproceedings{tang2026pymeta,
  title={Py{META}: Evaluating Student Code Diagnosis on and Beyond the First Execution Error},
  author={Ziqi Tang and Chuyue Li and Jingyi Wang and Yu Wu and Kazuma Hashimoto and Lingyu Gao},
  booktitle={NeurIPS 2026 Trust-AI-Eval Workshop},
  year={2026},
  url={https://openreview.net/forum?id=Fz4nqncIlh}
}
```

- **Older dataset documentation:** The [earlier arXiv version](https://arxiv.org/abs/2606.30610v1) used the title *PyMETA: A Benchmark Dataset for Hierarchical Student Code Error Classification with Python-Interpreter-Based Labels* and listed Chuyue Li first. The pinned dataset revision remains the data-provenance reference; the [pinned upstream GitHub README](https://github.com/Circle-Cat/pymeta/blob/5e915fcc3ff0b01526086fe0b343540434273532/README.md) and [revised paper](https://arxiv.org/abs/2606.30610) support the paper citation above.
- **CodeBERT:** Zhangyin Feng and coauthors, *CodeBERT: A Pre-Trained Model for Programming and Natural Languages* (2020), [paper](https://arxiv.org/abs/2002.08155).

The repository's [CITATION.cff](CITATION.cff) cites this software and does not invent a journal publication or DOI.
