# Compact Multimodal Concept Projections for Predicting News Sharing

Ziming Wang and Xiangwei Kong

## Overview

This repository accompanies the paper and provides the core code, model configurations, aggregate inputs and instructions for reproducing the primary CMFeed prediction results. The study measures the same 14 concepts separately in social media post text, news article bodies and images.

Four models predict log(1 + shares) for 1,873 posts. C0 uses common controls. CK adds 42 concept scores, CP adds 42 source-specific principal components fitted on the training data, and CE adds 3,072 embedding coordinates. All four use the same 1,667 dependency groups across five repetitions of grouped five-fold cross-validation.

## Quick start

Download the repository and run this command from its root with Python 3.9 or later. It uses the Python standard library and the included aggregate inputs.

```bash
python reproduce.py
```

The command reconstructs **Table 2** (R², RMSE and MAE) from fold-level error totals. It also reports **all six paired R² comparisons**, with confidence intervals and Benjamini–Hochberg-adjusted p-values calculated using the archived bootstrap estimates.

## Data and model refitting

Obtain CMFeed v1 from the dataset authors and follow the reuse terms in the deposit. Supplementary Section S7 of the paper contains the fixed concept descriptions. [CMFeed v1 on Zenodo](https://doi.org/10.5281/zenodo.11409612)

Exact refitting requires the original numerical features and historical publisher-availability indicator. The guide also describes a sensitivity analysis for readers without that indicator. The paper and supplementary materials document the human evaluations and the external MIND/IM-MIND analyses. [Feature preparation and refitting guide](REPRODUCE.md)

## Repository contents

| Path | Purpose |
|---|---|
| [reproduce.py](reproduce.py) | Reconstruct Table 2 and the six paired comparisons |
| [resources/](resources/) | Fold totals and bootstrap estimates |
| [REPRODUCE.md](REPRODUCE.md) | Source files, environments and commands |
| [preparation/](preparation/) | Visual features, encoder setup and model-input preparation |
| [refit.py](refit.py) | Fit all four conditions and run the group bootstrap |
| [model.py](model.py) | Source-specific PCA and nested LightGBM fitting |
| [splits.py](splits.py) | Grouped cross-validation and early-stopping partitions |
| [requirements-training.txt](requirements-training.txt) | Training dependencies |

## Citation and contact

Ziming Wang and Xiangwei Kong. *Compact Multimodal Concept Projections for Predicting News Sharing*. Manuscript under revision.

Corresponding author: Xiangwei Kong ([kongxiangwei@zju.edu.cn](mailto:kongxiangwei@zju.edu.cn)).
