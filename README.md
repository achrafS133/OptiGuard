# OptiGuard AI

**Multi-task fundus screening** for diabetic retinopathy (DR), glaucoma, and cataract — with Grad-CAM explainability, a FastAPI inference service, and a browser demo for research workflows.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)](.github/workflows/ci.yml)

> **Clinical disclaimer:** Research and decision-support prototyping only. Not a medical device. Do not use as the sole basis for diagnosis, treatment, or referral.

---

## At a glance

| | |
|---|---|
| **Repository** | [github.com/achrafS133/OptiGuard](https://github.com/achrafS133/OptiGuard) |
| **Backbone** | EfficientNet-B0 @ 320×320 (timm), multi-head outputs |
| **Tasks** | Binary DR (referable vs non-referable), binary glaucoma, binary cataract |
| **Training** | PyTorch Lightning, AMP, focal/BCE losses; GPU on Kaggle (T4) or local CUDA |
| **Serving** | REST API + upload UI at `/demo`, optional Grad-CAM overlays |
| **Latest checkpoint** | `models/checkpoints/best.ckpt` (download from Kaggle output; not in git) |

---

## Results (held-out test)

Evaluation on the local processed test split (`n = 284` images) using the Kaggle-trained checkpoint:

| Task | Accuracy | ROC-AUC | Referable sensitivity |
|------|----------|---------|------------------------|
| DR | 84.5% | 0.77 | 33.3% |
| Glaucoma | 93.7% | 0.76 | 0%* |
| Cataract | 91.6% | **0.97** | 100% |

\*Glaucoma at default argmax threshold predicted all negatives on this split — see [reports/evaluation.md](reports/evaluation.md) for confusion matrices and calibration notes.

<p align="center">
  <img src="docs/images/evaluation-test-results.png" alt="Bar chart of test accuracy, ROC-AUC, and referable sensitivity per task" width="720"/>
</p>

Full metrics: [reports/evaluation.md](reports/evaluation.md) · [reports/evaluation.json](reports/evaluation.json)

---

## Data pipeline

Public fundus data only (ODIR-5K via Hugging Face / Kaggle prep scripts). Flow: fetch → QC & dedup → **patient-level** train/val/test splits → CLAHE preprocessing → per-split label CSVs (`dr_grade`, `glaucoma`, `cataract`).

<p align="center">
  <img src="docs/images/dataset-pipeline.png" alt="Dataset split sizes and positive label counts per task" width="720"/>
</p>

| Split | Images (local processed) | DR+ | Glaucoma+ | Cataract+ |
|-------|--------------------------|-----|-----------|-----------|
| Train | 1,325 | — | — | — |
| Val | 284 | — | — | — |
| Test | 284 | — | — | — |

For the full Kaggle preparation run (larger filtered corpus), see [kaggle/README.md](kaggle/README.md) and `scripts/prepare_kaggle_odir.py` (~4.2k / 914 / 906 split).

```bash
# Local ingest (Hugging Face ODIR)
python scripts/fetch_public_data.py
python scripts/prepare_data.py
```

---

## Demo & API tests

Start the server (checkpoint path via `MODEL_PATH`):

```bash
set MODEL_PATH=models\checkpoints\best.ckpt
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Interactive docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Upload UI:** [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo)

<p align="center">
  <img src="docs/images/demo-inference.png" alt="OptiGuard demo page with fundus upload and multi-task prediction results" width="820"/>
</p>

<p align="center">
  <img src="docs/images/api-test-suite.png" alt="Summary of GET /health response and pytest API test run" width="720"/>
</p>

```bash
pytest tests/test_api.py tests/test_schemas.py -q
```

Regenerate README figures (server must be running for live API cards):

```bash
python scripts/capture_demo_screenshot.py
python scripts/capture_api_test_card.py
```

---

## Quick start

### Install

```bash
git clone https://github.com/achrafS133/OptiGuard.git
cd OptiGuard

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -e ".[dev]"
copy .env.example .env          # adjust MODEL_PATH, LOG_LEVEL, etc.
```

Place `best.ckpt` under `models/checkpoints/` (see [Train on Kaggle](#train-on-kaggle-free-gpu)).

### Train (local)

```bash
optiguard-train --config configs/train_config.yaml
```

Defaults target **B0 @ 320px, batch 8** for ~8 GB GPUs. CPU fallback: `configs/train_local_cpu.yaml`.

### Evaluate

```bash
python scripts/evaluate.py --checkpoint models/checkpoints/best.ckpt --config configs/train_kaggle.yaml
```

### Docker

```bash
docker compose -f deployment/docker/docker-compose.yml up --build
```

---

## Train on Kaggle (free GPU)

End-to-end notebook and kernel settings: **[kaggle/README.md](kaggle/README.md)**

1. Upload dataset or run `scripts/prepare_kaggle_odir.py` in the kernel.
2. Train with `configs/train_kaggle.yaml` (batch 16, monitor `val/auc_dr`).
3. Download outputs: `kaggle kernels output <your-kernel> -p models/checkpoints`

Best validation DR AUC on the Kaggle split: **~0.78** (see kernel logs).

---

## Project layout

```
OptiGuard/
├── configs/                 # train_config.yaml, train_kaggle.yaml, …
├── docs/images/             # README figures (dataset, eval, demo, tests)
├── kaggle/                  # Kaggle workflow documentation
├── reports/                 # evaluation.md / .json
├── scripts/                 # data prep, evaluate, screenshot helpers
├── src/api/                 # FastAPI app, schemas, static demo
├── src/data/                # datasets, augmentations, preprocessing
├── src/models/              # architecture, Lightning training, Grad-CAM
└── tests/                   # pytest (API + schemas)
```

Internal Python modules may still use the historical `OphthalmoGuard*` prefix; the product name is **OptiGuard AI**.

---

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL_PATH` | `models/checkpoints/best.ckpt` | Lightning checkpoint |
| `OPTIGUARD_TRAINED_TASKS` | inferred from checkpoint | Comma-separated task list fallback |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `LOG_JSON` | `false` | JSON logs to `logs/optiguard.log` |
| `CORS_ORIGINS` | `*` | Allowed browser origins |

Training hyperparameters: `configs/train_config.yaml` and `configs/train_kaggle.yaml`.

---

## Development

```bash
ruff check src tests
black --check src tests
pytest tests -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Privacy & compliance

Utilities in `src/utils/privacy.py` sketch de-identification patterns. Production deployment in regulated settings requires your own validation, risk assessment, and legal review — this repository does not confer HIPAA, CE, or FDA clearance.

---

## License

MIT — see [LICENSE](LICENSE). Changelog: [CHANGELOG.md](CHANGELOG.md).