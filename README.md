# Predicting news sharing on CMFeed

Four models predict log(1 + shares) for 1,873 news posts. C0 uses common controls. CK adds 42 concept scores, CP adds 42 training-derived principal components, and CE adds 3,072 embedding coordinates. The conditions share 1,667 dependency groups and five repetitions of grouped five-fold cross-validation.

## Reproduce the published numbers

Download this repository and run the following command from its root with Python 3.9 or later. This calculation uses only the Python standard library and the two aggregate files in [resources](resources/).

```bash
python reproduce.py
```

The output gives **Table 2** (mean and sample SD of pooled out-of-fold R², RMSE and MAE) and the six paired R² contrasts reported for the primary CMFeed comparison. For CK versus C0 the expected gain is **0.0202**, the pointwise 95% interval is **[0.0088, 0.0316]**, and the BH-adjusted *q* is **0.0036**. The calculation pools held-out error totals within each repetition and uses the archived bootstrap distributions for inference.

## Refit the models

[REPRODUCE.md](REPRODUCE.md) describes the input files, independent environments, feature preparation, model fitting and optional generation of new bootstrap distributions. The original CMFeed files come from the dataset authors, and the matched descriptions come from Supplementary Section S7 of the article. Exact refitting uses the original numerical features and historical publisher-availability indicator. Readers without that indicator can run a clearly labelled sensitivity analysis. This repository covers the primary CMFeed comparison; the human evaluations and external MIND experiments are documented separately in the article and supplement.

[CMFeed v1 deposit](https://doi.org/10.5281/zenodo.11409612) · [Grouped partitions](splits.py) · [PCA and LightGBM](model.py) · [Four-condition refitting and group bootstrap](refit.py)
