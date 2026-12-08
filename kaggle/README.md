# Train OptiGuard on Kaggle

Use a **GPU notebook** on Kaggle — no local disk space for PyTorch CUDA.

## 1. Create the notebook

1. Open [Kaggle Notebooks](https://www.kaggle.com/code).
2. **New Notebook** → **Settings**:
   - **Accelerator:** GPU T4 x2 (or P100)
   - **Internet:** On (to clone GitHub + optional Hugging Face)
   - **Persistence:** File downloads on (to keep `best.ckpt`)

## 2. Add datasets

Click **Add Input** and add:

| Dataset | Slug | Purpose |
|---------|------|---------|
| ODIR-5K | `andrewmvd/ocular-disease-recognition-odir5k` | Multi-task (D/G/C) |
| (Optional) APTOS 2019 | `aptos2019-blindness-detection` | 5-class DR only |

## 3. Notebook cells (copy/paste)

### Setup

```python
!git clone -q https://github.com/achrafS133/OptiGuard.git
%cd OptiGuard
!pip install -q -e .
```

### Data (ODIR)

```python
!python scripts/prepare_kaggle_odir.py \
  --kaggle-input /kaggle/input/ocular-disease-recognition-odir5k

!python scripts/prepare_data.py
```

### Train

```python
!optiguard-train --config configs/train_kaggle.yaml
```

### Evaluate (optional)

```python
!python scripts/evaluate.py --config configs/train_kaggle.yaml \
  --checkpoint /kaggle/working/models/checkpoints/best.ckpt
```

### Download checkpoint

After the run, open **Output** → `models/checkpoints/best.ckpt` → Download.  
Use it locally: `MODEL_PATH=models/checkpoints/best.ckpt`

## 4. Smoke test (fast)

```python
!optiguard-train --config configs/train_smoke.yaml --debug
```

## 5. APTOS (5-class DR) — optional

If you only add APTOS, use Hugging Face fetch inside Kaggle or unzip competition data, then:

```python
# After mounting aptos2019-blindness-detection under /kaggle/input/...
# Copy train.csv + train_images into data/raw/aptos/ and run prepare_data.py
# Set model.num_classes.dr: 5 in a copy of train_kaggle.yaml
```

## Tips

- **VRAM:** If OOM, set `data.batch_size: 8` in `configs/train_kaggle.yaml`.
- **Time:** 25 epochs on full ODIR can approach the 9–12h limit; reduce `max_epochs` or use `--debug` first.
- **W&B:** Set `logging.use_wandb: true` and add `WANDB_API_KEY` in notebook secrets.

## Disclaimer

Research / decision-support only — not for clinical decisions on real patients.