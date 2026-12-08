# Changelog

All notable changes to OptiGuard AI are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.0] - 2026-11-16

### Added

- `scripts/fetch_public_data.py` — Hugging Face ODIR ingest + optional Kaggle APTOS
- Patient-level splits, QC filtering, deduplication in `scripts/prepare_data.py`
- `scripts/evaluate.py` and `reports/evaluation.md` generation
- Browser demo at `/demo` (`static/index.html`) with research disclaimer
- `data/manifest.json` provenance tracking

### Changed

- Training defaults: EfficientNet-B0, 320px, batch 8, binary multi-task heads (DR/glaucoma/cataract)
- API inference aligned with training config (softmax glaucoma, shared image size)
- Prediction responses include explicit non-clinical `disclaimer`

## [0.2.1] - 2026-11-04

### Added

- DR-only / auto task detection for training (`tasks.mode` in config)
- Loss masking for inactive tasks; API flags for untrained task heads
- Expanded pytest coverage (model forward, dataset collate, task labels)

### Changed

- Training metrics and early stopping monitors aligned with Lightning log keys
- Optional W&B via `logging.use_wandb`
- API health/predict responses include `trained_tasks` and `checkpoint_loaded`

## [0.2.0] - 2026-11-04

### Added

- GitHub Actions CI (lint + pytest)
- `tests/` suite for API health and schema validation
- MIT `LICENSE`, `CONTRIBUTING.md`, `.env.example`, pre-commit config
- Root API route and structured logging integration
- Docker healthcheck dependencies (`curl`) and simplified Compose stack

### Changed

- README rewritten for OptiGuard branding, Windows paths, and operational docs
- Package metadata bumped to `optiguard-ai` 0.2.0 with CLI aliases
- API static asset directories created at startup (fixes missing `static/` on fresh clones)

### Fixed

- Docker Compose referenced missing `nginx.conf` — nginx config added; stack remains optional
- Upload validation when `content_type` is absent

## [0.1.0] - 2026-01-17

### Added

- Initial multi-task fundus model, training pipeline, FastAPI service, and notebooks
