# OptiGuard AI

**Multi-task fundus screening for diabetic retinopathy, glaucoma risk, and cataract severity** — with Grad-CAM explainability and a production-oriented FastAPI service.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)](.github/workflows/ci.yml)

> **Clinical disclaimer:** This software is for research and decision-support prototyping only. It is not a medical device and must not be used as the sole basis for diagnosis or treatment.

## Features

| Area | Details |
|------|---------|
| **Tasks** | DR (5-class APTOS-style), glaucoma (binary), cataract (4-grade) |
| **Model** | EfficientNet-B4 backbone, multi-head outputs, optional attention pooling |
| **Training** | PyTorch Lightning, mixed precision, focal/BCE losses, W&B hooks |
| **Inference** | REST API with quality checks, safety flags, and Grad-CAM overlays |
| **Ops** | Docker image, structured logging, example CI pipeline |

## Quick start

### Requirements

- Python 3.10 or 3.11
- 16 GB RAM recommended; NVIDIA GPU optional but preferred for training
- Fundus datasets placed under `data/` (see [Data preparation](#data-preparation))

### Install

```bash
git clone https://github.com/your-org/OptiGuard.git
cd OptiGuard

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -e ".[dev]"
```

Copy environment defaults and adjust paths:

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # Unix
```

### Train

```bash
optiguard-train --config configs/train_config.yaml
# or
python -m src.models.train --config configs/train_config.yaml
```

Checkpoints are written to `models/checkpoints/` (gitignored).

### Run the API

```bash
optiguard-serve
# or
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for interactive OpenAPI docs, or [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) for the upload UI (research disclaimer shown).

### Docker

```bash
docker compose -f deployment/docker/docker-compose.yml up --build
```

Set `MODEL_PATH` to your checkpoint inside the container (default: `/app/models/checkpoints/best.ckpt`).

## Data preparation

Licensed public data only (no clinical web scraping):

```bash
# 1) Fetch ODIR fundus images from Hugging Face (default)
python scripts/fetch_public_data.py

# Optional: also pull APTOS 2019 from Kaggle (requires ~/.kaggle/kaggle.json)
python scripts/fetch_public_data.py --aptos

# 2) QC, deduplication, patient-level splits, CLAHE preprocessing
python scripts/prepare_data.py
```

Outputs:

- `data/raw/combined_manifest.csv` — merged source manifest
- `data/manifest.json` — provenance (sources, licenses)
- `data/processed/{train,val,test}/` + `*_labels.csv` with `dr_grade`, `glaucoma`, `cataract`

ODIR provides **binary presence** labels (not full DR 0–4 grading). For 5-class DR, add APTOS via `--aptos`.

### Train, evaluate, serve

```bash
optiguard-train --config configs/train_config.yaml
python scripts/evaluate.py --checkpoint models/checkpoints/best.ckpt
set MODEL_PATH=models/checkpoints/best.ckpt
optiguard-serve
```

Defaults in `configs/train_config.yaml` target **EfficientNet-B0 @ 320px, batch 8** for ~8 GB GPUs (e.g. RTX 2070 Super). Install CUDA wheels with `scripts/install_pytorch_cuda.ps1` (requires several GB free on the system drive).

If CUDA wheels cannot be installed, use `configs/train_local_cpu.yaml` (shorter run, 256px).

## Project layout

```
OptiGuard/
├── configs/              # Training YAML
├── deployment/docker/    # Dockerfile & Compose
├── docs/                 # Figures and supplementary docs
├── notebooks/            # EDA and training notebooks
├── scripts/              # Data ingest helpers
├── src/
│   ├── api/              # FastAPI app & schemas
│   ├── data/             # Datasets, augments, preprocessing
│   ├── models/           # Architecture, train loop, explainability
│   └── utils/            # Logging, privacy helpers
└── tests/                # Unit tests (pytest)
```

Internal Python symbols still use the `OphthalmoGuard*` prefix from the original codebase; the product name is **OptiGuard AI**.

## Configuration

Primary training settings live in `configs/train_config.yaml` (backbone, batch size, losses, early stopping, checkpoint monitors).

Environment variables for the API:

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL_PATH` | `models/checkpoints/best.ckpt` | Lightning / PyTorch checkpoint |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `LOG_JSON` | `false` | JSON logs to `logs/optiguard.log` |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |

## Development

```bash
ruff check src tests
black --check src tests
pytest tests -q
pre-commit run --all-files   # after pip install pre-commit && pre-commit install
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions.

## Privacy & compliance notes

Utilities in `src/utils/privacy.py` sketch de-identification and audit patterns. Deploying in regulated environments requires your own risk assessment, BAAs, and validation — this repo does not certify HIPAA/CE marking by itself.

## License

MIT — see [LICENSE](LICENSE).

## Changelog

See [CHANGELOG.md](CHANGELOG.md).
