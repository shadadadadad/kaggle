# Brain-to-Text 25 — Kaggle Project

This folder contains a reproducible project template for the Kaggle competition. Since I can’t access the competition page from here, the pipeline is configurable so you can quickly adapt it once you download the dataset.

## Quick Start

1) Download data via Kaggle CLI (from this folder):

```bash
kaggle competitions download -c brain-to-text-25 -p data
cd data && unzip -o brain-to-text-25.zip && cd ..
```

2) Inspect files, then set the dataset paths and columns in `config/default.yaml`:
- `data.train_file`: training file path (csv/parquet)
- `data.test_file`: test file path (csv/parquet)
- `data.id_column`: ID column name used in submission
- `data.target_column`: Target column name (if train has it)
- `task.type`: `auto`, `classification`, or `regression`
- `submission.prediction_column`: required submission column name

3) Create and activate an environment, then install requirements:

```bash
python -m venv .venv
.venv\\Scripts\\Activate.ps1  # PowerShell
pip install -U pip -r requirements.txt
```

4) Train CV models and produce out-of-fold diagnostics:

```bash
python scripts/train.py --config config/default.yaml
```

5) Run inference on test and create `submissions/submission.csv`:

```bash
python scripts/infer.py --config config/default.yaml
```

6) Submit to Kaggle:

```bash
kaggle competitions submit -c brain-to-text-25 -f submissions/submission.csv -m "baseline"
```

## Project Structure

- `config/`: YAML configs for data paths and modeling options
- `src/`: Minimal, flexible training and inference code
- `scripts/`: Entry points for train/infer
- `data/`: Put downloaded competition data here (gitignored)
- `models/`: Trained fold models and OOF artifacts (gitignored)
- `submissions/`: Generated submissions

## Competition Specifics

- Task: sequence-to-text decoding from intracortical neural activity (256 electrodes) to sentences.
- Splits: predefined `train`, `val`, `test`; labels only for train/val.
- Metric: aggregate word error rate (WER) over the 1,450 test sentences.
- Submission: CSV with columns `id` and `text`; `id` increments 0..1449 in chronological order by session (e.g., `t15.2023.08.13`, `t15.2023.08.18`, `t15.2023.08.20`, ...). Punctuation is ignored for scoring; apostrophes count as part of words.
- Files: per-session `data_test.hdf5` files for held-out evaluation (train/val have transcripts).

This repo includes a WER implementation and text normalization aligned with the description. Next we’ll add an HDF5 loader and a CTC baseline (or the phoneme+LM pipeline) once the exact file keys are confirmed.

## Winning Gameplan (high‑level)

- CV you can trust: mirror Kaggle metric, split logic per competition guidelines (subject/session leaks). Adjust `config/default.yaml` split type if needed.
- Strong baselines: start simple (ridge/logistic) to verify CV≈LB. Upgrade incrementally (GBDTs, shallow NN) once CV is stable.
- Error analysis: save OOF, analyze bad cases by group (subject, session, length). Add leakage checks.
- Feature iteration: targeted features from domain insights; robust scaling; if timeseries, windowing/aggregates; if text labels, consider character/phoneme modeling.
- Ensembling: blend diverse models with CV weights; stack if CV supports it.
- Private-LB resilience: regularize, bag across seeds/folds, avoid over-tuning to public split.

> Note: If the competition uses a specific file format or scoring, reflect it in `config/default.yaml` and `src/metrics.py`. The pipeline is designed to be easily adapted.

## Next Steps

- Configure `config/bt25.yaml` with dataset root and session ordering for submission.
- Add the downloaded dataset under `data/` preserving per-session folders and HDF5 files.
- I will implement: (1) flexible HDF5 loader (`src/data_bt25.py`), (2) a CTC baseline model (`scripts/train_ctc.py`, `scripts/infer_ctc.py`), and (3) optional n‑gram LM rescoring hooks.
- If you can share the HDF5 key structure (e.g., spikes array key and transcript key), I’ll wire the loader immediately.
