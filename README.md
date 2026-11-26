# Structure, not appearance: a 3D JEPA for CT learns an intuitive model of anatomy

Code for the MIDL 2027 paper: CT-JEPA (3D joint-embedding predictive architecture for CT), its capability-matched
pixel-prediction twin, the JEPA design comparison, and the **Intuitive-Anatomy** violation-of-expectation benchmark.

> Status: research code, being cleaned up for release. Pre-trained weights will be released after acceptance.

## Layout
| Path | Content |
|---|---|
| `paths.py` | all data / cache locations (environment variables `CTRATE_ROOT`, `CTJEPA_CACHE`, `CTJEPA_DATA`) |
| `data/` | CT-RATE preprocessing (1.5 mm RAS, body crop), crop dataset, sampling centres |
| `model.py`, `model_v1.py`, `train_v1.py` | encoder, coordinate-query cross-attention predictor, SIGReg, masking, training |
| `configs/` | arguments of every run in the paper (CT-JEPA / HU twin S/B/L, design variants) |
| `e2_residual.py` | surprise maps (every token masked once, 8 interleaved groups per tile) |
| `probe_v1.py`, `probe_v2.py`, `e0_confusion.py` | frozen-encoder segmentation probes (ML-linear, Dense EP) and E0 confusion |
| `ctrate_anom.py`, `ctrate_anom_controls.py`, `nlst/` | label-free detection of real abnormalities (CT-RATE, NLST) |
| `baselines/` | PatchCore (WRN-50 / CT-FM / own features), 3D AE / DAE, evaluation |
| `voe/` | Intuitive-Anatomy benchmark: edits, sham edits, appearance perturbations, scoring, tables and figures |

## Setup
```bash
export CTRATE_ROOT=/path/to/CT-RATE/dataset
export CTJEPA_CACHE=/path/to/large/cache
export CTJEPA_DATA=/path/to/other/datasets
python data/preprocess_ctrate.py --out $CTJEPA_CACHE/ctrate_1p5mm_full   # see --help
python data/precompute_centers.py
```
Dependencies: PyTorch, numpy, scipy, scikit-learn, nibabel, matplotlib; MONAI 1.4 + safetensors for the CT-FM baseline.

## Pre-training
```bash
# CT-JEPA ViT-B (configs/full_b_jepa.json)
python train_v1.py --mode sigreg --stopgrad --lam 0.3 --sr_on pre --sr_pool region --query_mode center --pred_lr_mult 5 \
  --tgt_aug indep --enc b --epochs 400 --epoch_size 2000 --cache $CTJEPA_CACHE/ctrate_1p5mm_full \
  --exclude voe/heldout_negatives.json --out runs/full_b_jepa
# HU twin: --target hu ; design variants: see configs/midl_b_*.json
```

## Benchmark and evaluation
```bash
python voe/make_rib_removal.py; python voe/make_edits_b.py; python voe/make_sham.py
python voe/run_surprise.py --pilot $CTJEPA_CACHE/voe_pilot2 --conds null remove_rib_R6 ... --models tag=runs/full_b_jepa/ckpt_last.pt
python probe_v2.py --ckpt runs/full_b_jepa/ckpt_last.pt --out runs/full_b_jepa/probe_v2.json
python e0_confusion.py --ckpt runs/full_b_jepa/ckpt_last.pt --out runs/e0/full_b_jepa.json
```
`voe/heldout_negatives.json` lists the CT-RATE patients reserved for the benchmark (never used for pre-training).

## Data
CT-RATE (https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) and NLST (via NCI IDC / CDAS) are not redistributed;
obtain them under their own terms.

## TODO before public release
- [ ] Null re-synthesis for the benchmark relies on a tokenizer / refiner that is not public: release the null volumes or a fallback
- [ ] Environment file, end-to-end smoke test, citation (code: MIT, see LICENSE; weights trained on CT-RATE: non-commercial)
