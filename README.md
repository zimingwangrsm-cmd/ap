# Predicting news sharing on CMFeed

Selected methods from the CMFeed news-sharing study. The outcome is the log of one plus the share count. Four LightGBM models share the same controls and differ in their representation of the post text, article body and news image.

| Model | Content features added to the controls |
|---|---|
| C0 | None |
| CK | 14 concept scores per source |
| CP | 14 principal components per source, estimated on the training partition |
| CE | 1,024 embedding coordinates per source |

The analysis used 1,873 posts in 1,667 dependency groups. Each of five repetitions held out one fifth of the groups at a time. Three inner folds selected the LightGBM settings by pooled validation RMSE. The final fit used the median number of boosting rounds selected for the winning settings.

- [splits.py](splits.py) assigns dependency groups to outer test, inner validation and early-stopping partitions.
- [model.py](model.py) implements source-specific PCA, model selection and held-out prediction. The caller supplies the outcome and a function that builds the design matrix using the specified training rows.

The analysis used scikit-learn 1.6.1 and LightGBM 4.6.0. CMFeed v1 is available from the dataset authors under the terms listed in their deposit. [CMFeed v1 on Zenodo](https://doi.org/10.5281/zenodo.11409612)
