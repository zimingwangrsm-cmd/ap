# Reproducing the primary CMFeed comparison

## 1. Reconstruct Table 2 and the six contrasts

Run `python reproduce.py` from the repository root with Python 3.9 or later. This step uses the archived aggregate inputs and requires no model training. The four conditions, five repetitions and five outer folds give 100 rows. Each row of `resources/fold_totals.csv` represents a condition, repetition and outer test fold. The fields are the number of posts, the sum and sum of squares of log(1 + shares), the sum of squared prediction errors (SSE), and the sum of absolute errors (SAE). Pool the five folds within a repetition. For pooled sample size N and total sum of squares TSS = sum_y2 − sum_y²/N, R² = 1 − SSE/TSS, RMSE = √(SSE/N), and MAE = SAE/N. Table 2 reports the mean and sample SD across the five repetitions.

The six columns of `resources/bootstrap_quantiles.csv.gz` contain the 5,000 empirical bootstrap estimates of each paired R² difference, sorted independently within each column. A row in this file is an order statistic, with no link to any news post or to a shared draw across columns. The original resampling unit was the dependency group, with common draws across conditions and repetitions. The script reconstructs linear percentile intervals, two-sided centered bootstrap p-values with the add-one correction, and the Benjamini–Hochberg adjustment across the six contrasts. Regenerating draws from newly fitted predictions is described in step 4.

## 2. Obtain the source material for a fresh fit

| Resource | Acquisition and use |
|---|---|
| CMFeed v1 | Obtain **CMFeed.csv** and **Images.zip** under Files on the [Zenodo record](https://doi.org/10.5281/zenodo.11409612). Follow the reuse terms stated in the Zenodo record. Leave the ZIP intact. The deposit MD5s are `c4f5e5e4a9385ab4153927e7199f587a` and `ec2ddc8fe6f28b1732e3b1a61793dbd1`, respectively. Preparation checks the source files using SHA-256. |
| Fixed concept definitions and anchors | Use the article's supplementary Word file containing the fourteen primary five-pair tables in Section S7. The input reader checks all 140 descriptions and their order against the primary measurement. If using another document format, transcribe S7 into a UTF-8 CSV with columns `concept,pair,positive,control`; concept indices 1–14 follow the study's order, pair indices 1–5 follow the rows. |
| Embedding encoder | [Jina-CLIP-v2](https://huggingface.co/jinaai/jina-clip-v2), revision `e10d47f5691d0454a0fb5d13f46f2199b74cb436`. The acquisition helper downloads pinned snapshots, including the nested tokenizer and implementation files, from the model publisher and checks hashes. |
| Aesthetic scorer | Obtain the aesthetic MobileNet NIMA weights from the [upstream model directory](https://github.com/idealo/image-quality-assessment/tree/dceaf7c2d218bc6e80b21d6e147e3b56a21b7f31/models/MobileNet). Required file: `weights_mobilenet_aesthetic_0.07.hdf5`. Expected SHA-256: `e563ad91b3d47410e45f7238f07ab8f6abd1bd0c4b18a4b0af9c681a21a91cb2`. |
| Historical publisher availability | The baseline includes one bit indicating whether the historical publisher lookup succeeded (1,839 known and 34 unknown). The CMFeed deposit does not contain this study-derived observation. Exact primary refitting requires it for the original cohort. The preparation command accepts a locally held two-column CSV, `Id,publisher_known`, with one 0/1 value per retained post. The public release provides aggregate results; post-linked research records and feature caches remain with the authors. A live publisher lookup measures current availability. |

The news text, third-party media and source metadata are obtained through the custodians. Model weights are obtained under the upstream terms. The released analysis resources contain aggregate numerical results.

## 3. Prepare features locally

Use three isolated environments on Linux. Set `VIS` to the Python 3.9.13 visual interpreter and `ENC` and `TRAIN` to separate Python 3.9.23 interpreters. Set `DATA` to the directory containing the two CMFeed files, `WORK` to a writable directory outside the repository, `NIMA` to the weights file, and `SUPPLEMENT` to the supplementary Word file or local anchor CSV. Keep local outputs in the work directory.

```bash
mkdir -p "$WORK"
"$VIS"   -m pip install -r preparation/requirements-visual.txt
"$ENC"   -m pip install -r preparation/requirements-encoder.txt
"$TRAIN" -m pip install -r requirements-training.txt

"$VIS" preparation/appearance.py --generate \
  --cmfeed-csv "$DATA/CMFeed.csv" --images-zip "$DATA/Images.zip" \
  --nima-weights "$NIMA" --output-file "$WORK/visual.npz"

"$ENC" preparation/encoder.py --hf-home "$WORK/hf" --download
```

Use the official contrib build of OpenCV in the visual environment; the two compositional features use `cv2.saliency`. In the original cohort 1,850 images contributed aesthetic scores and 1,846 contributed both compositional features.

**With the historical availability file**, set `STATUS` to its path. The output directory must be new. Use `--device cpu` or a compatible CUDA device for the content encoder. The shared directions are computed on CPU.

```bash
"$ENC" preparation/inputs.py --data "$DATA" --visual "$WORK/visual.npz" \
  --anchors "$SUPPLEMENT" --hf-home "$WORK/hf" --publisher-status "$STATUS" \
  --output-dir "$WORK/primary" --device cuda:0
```

**For the sensitivity refit without the historical indicator**, use the same preparation command with `--omit-publisher-status` in place of `--publisher-status "$STATUS"` and set `--output-dir "$WORK/sensitivity"`. Training removes the resulting constant indicator. To fit and summarize this variant, run:

```bash
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
"$TRAIN" refit.py "$WORK/sensitivity/inputs_no_publisher_mask.npz" "$WORK/sensitivity/folds.csv"
python reproduce.py --folds "$WORK/sensitivity/folds.csv"
```

Report these values as sensitivity results. Step 4 uses the primary inputs.

The pipeline groups 2,136 source posts before retaining 1,873 with exact integer share counts; 243 blank and 20 abbreviated counts are excluded. Exact normalized post/body text, canonical URLs, selected image hashes and body-embedding cosine similarity ≥0.95 define edges; group labels encode transitive components. Article bodies use 256-token chunks with 32-token overlap. The first decodable image is selected; the 23 posts without observed images remain in the primary analysis. Operating system, encoder runtime and device can affect newly generated embeddings, particularly images. A new encoding run need not yield the exact archived numbers even with identical weights. The paper's re-encoding analyses address this variation.

## 4. Refit and evaluate

```bash
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4

# One outer test fold for all four conditions (376 test posts)
"$TRAIN" refit.py "$WORK/primary/inputs.npz" "$WORK/example.csv" --repeat 0 --fold 0

# All five repetitions and a newly computed 5,000-draw group bootstrap
"$TRAIN" refit.py "$WORK/primary/inputs.npz" "$WORK/full.csv" \
  --bootstrap "$WORK/bootstrap.csv.gz"
python reproduce.py --folds "$WORK/full.csv" --bootstrap "$WORK/bootstrap.csv.gz"
```

`refit.py` expects aligned arrays in one NPZ: group labels and URL domains (Unicode), exact integer shares, 26 numeric control columns (three log counts, ten text statistics per text source and three image statistics), seven A/Z controls, one Boolean publisher-availability bit, three Boolean source indicators, 3 × 14 concept scores, and 3 × 1,024 embedding coordinates per post. Source order is post, body, image. Output paths must be unused. Omit `--bootstrap` for prediction metrics only.

All four conditions use the same train/test assignments. Source-specific PCA and the shared transformations are fitted within the actual fit subset, including the early-stopping stage. Each outer fit uses three grouped inner folds and the same three LightGBM candidates. Predictions are pooled across outer folds for each repetition. The optional bootstrap samples whole dependency groups with replacement, applies the same draws to all models, and retains the mean paired R² difference across repetitions. The six inference results are conditional on those fitted predictions.
