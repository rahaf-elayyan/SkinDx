# Foundation Model Fusion and Imbalance Interventions for Dermoscopic Lesion Classification

Code for the paper *Foundation Model Fusion and Imbalance Interventions for Dermoscopic Lesion
Classification: A Leak-Free and Cross-Site Evaluation* (T. Alsarhan, R. Elyyan, O. Alkadi,
R. Murshidi, M. Qasaymeh).

We fuse a task-tuned ConvNeXt-Tiny (zero-initialised residual CBAM gate + patient-metadata branch)
with frozen embeddings from the PanDerm dermatology foundation model, and compare it with five
class-imbalance interventions on HAM10000 under MD5 deduplication and lesion-grouped stratified
5-fold cross-validation. The fused model is then tested on BCN20000 without retraining.

## Main results

| | Accuracy | Balanced acc. | Macro F1 | Macro AUC |
|---|---|---|---|---|
| Baseline, HAM10000 out-of-fold | 0.868 | 0.809 | 0.798 | 0.977 |
| PanDerm fusion, HAM10000 out-of-fold | 0.880 | 0.812 | 0.808 | 0.980 |
| PanDerm fusion, BCN20000 (no retraining) | 0.645 | 0.478 | 0.501 | 0.886 |

## Notebooks

| Notebook | In the paper |
|---|---|
| `01_baseline_v10` | Baseline (Table I) |
| `02_accj_v13` | ACCJ (Table I) |
| `03_prism_v12` | PRISM (Table I) |
| `04_egt_v16` | EGT (Table I), on top of the v13 ACCJ preprocessing |
| `05_ca_focal_sam_v11` | CA-Focal-SAM (Table I) |
| `06_dpr_v14` | DPR (Table I) |
| `07_panderm_fusion_v17` | Proposed model (Table I), linear probe (Tables VI and VII), Figs. 3 to 6 |
| `08_external_bcn20000` | External validation on BCN20000 (Tables II to IV) |
| `09_results_tables` | Table I with paired t-tests, Table V |

The version tags (v10, v11, ...) match the experiment names used for the files in `outputs/`.

## Setup

Experiments were run with Python 3.12.10, PyTorch 2.9.1 (CUDA 12.8), timm 1.0.29 and
scikit-learn 1.8.0 on a single RTX 5070.

```bash
pip install torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data and PanDerm

The datasets are not included in this repo. Download them from the original sources and follow
their licences:

- HAM10000: [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)
- BCN20000, labelled training partition: [Hernández-Pérez et al., 2024](https://doi.org/10.1038/s41597-024-03387-w)
- PanDerm: clone [SiyuanYan1/PanDerm](https://github.com/SiyuanYan1/PanDerm) and download the base
  checkpoint `panderm_bb_data6_checkpoint-499.pth`

Expected layout (paths in the notebooks are relative to the repo root):

```
data/
  HAM10000_metadata.csv
  HAM10000_images_part_1/
  HAM10000_images_part_2/
  bcn_20k_train.csv
  BCN_20k_train/
PanDerm/
pretrain_weight/
  panderm_bb_data6_checkpoint-499.pth
```

Don't install PanDerm's own `requirements.txt` into this environment, as it pins an older torch.

## Running

Run the notebooks from inside `notebooks/`.

1. `01_baseline_v10` first. It builds the deduplicated metadata (10,013 images after removing 2
   exact duplicates) and the preprocessing cache in `outputs/data_cache/`.
2. `02` to `07` in any order. One fold takes about 4 hours on an RTX 5070. All notebooks use the
   same lesion-grouped folds (`StratifiedGroupKFold`, 5 splits, seed 42).
3. `08_external_bcn20000` needs the v17 fold checkpoints.
4. `09_results_tables` only needs `outputs/metrics/`.

## Outputs, checkpoints and embeddings

- `outputs/metrics/` and `outputs/folds/` hold the out-of-fold metrics and per-fold log-probabilities
  for every configuration, plus the BCN20000 predictions. Notebook 09 runs on these alone.
- The [Releases](../../releases) page has the trained v17 fold checkpoints and the cached PanDerm
  embeddings for HAM10000 and BCN20000. Put the `.pt` files in `outputs/weights/` and the `.npz`
  files in `outputs/data_cache/`. With the cached embeddings in place, the PanDerm checkpoint is not
  needed.

## Citation

```bibtex
@article{alsarhan2026panderm,
  title   = {Foundation Model Fusion and Imbalance Interventions for Dermoscopic Lesion
             Classification: A Leak-Free and Cross-Site Evaluation},
  author  = {Alsarhan, Tamam and Elyyan, Rahaf and Alkadi, Omar and Murshidi, Rand and
             Qasaymeh, Munis},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  note    = {Under review},
  year    = {2026}
}
```
