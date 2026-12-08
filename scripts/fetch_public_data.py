"""
Download licensed public fundus datasets into data/raw/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.public_sources import (
    APTOS_KAGGLE_SLUG,
    ODIR_HF_DATASET,
    ODIR_LICENSE_NOTE,
    default_manifest,
    tasks_from_odir_label,
)
from src.utils.paths import project_root


def _write_manifest(manifest_path: Path, entry: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = default_manifest()
    manifest["sources"].append(entry)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def fetch_odir_huggingface(
    output_dir: Path,
    max_samples: int | None = None,
) -> Path:
    """Fetch ODIR fundus images from Hugging Face into data/raw/odir/."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install the datasets package: pip install 'datasets>=2.14.0'"
        ) from exc

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Hugging Face dataset: {ODIR_HF_DATASET}")
    dataset = load_dataset(ODIR_HF_DATASET, split="train")

    rows = []
    limit = len(dataset) if max_samples is None else min(max_samples, len(dataset))

    for idx in tqdm(range(limit), desc="Downloading ODIR"):
        sample = dataset[idx]
        patient_id = int(sample["patient_id"])
        label = str(sample["label"])
        image_id = f"odir_{patient_id}_{idx:05d}"
        dest = images_dir / f"{image_id}.png"

        pil_image = sample["image"]
        if not isinstance(pil_image, Image.Image):
            pil_image = Image.fromarray(pil_image)
        pil_image.convert("RGB").save(dest)

        task_cols = tasks_from_odir_label(label)
        rows.append(
            {
                "image_id": image_id,
                "patient_id": str(patient_id),
                "source": "odir_hf",
                "odir_label": label,
                **task_cols,
            }
        )

    manifest_csv = output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_csv, index=False)
    print(f"Saved {len(rows)} images to {images_dir}")
    return manifest_csv


def fetch_aptos_kaggle(raw_dir: Path, max_images: int | None = None) -> Path | None:
    """Optionally download APTOS 2019 from Kaggle (requires ~/.kaggle/kaggle.json)."""
    kaggle_dir = Path.home() / ".kaggle"
    if not (kaggle_dir / "kaggle.json").is_file():
        print("Kaggle credentials not found — skipping APTOS download.")
        return None

    aptos_dir = raw_dir / "aptos"
    aptos_dir.mkdir(parents=True, exist_ok=True)
    archive = aptos_dir / "aptos.zip"

    cmd = ["kaggle", "competitions", "download", "-c", APTOS_KAGGLE_SLUG, "-p", str(aptos_dir)]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"APTOS download failed: {exc}")
        return None

    zip_candidates = list(aptos_dir.glob("*.zip"))
    if not zip_candidates:
        print("No APTOS zip found after download.")
        return None

    with zipfile.ZipFile(zip_candidates[0], "r") as zf:
        zf.extractall(aptos_dir)

    labels_path = None
    for name in ("train.csv", "train_1.csv"):
        candidate = aptos_dir / name
        if candidate.is_file():
            labels_path = candidate
            break
    if labels_path is None:
        print("APTOS labels CSV not found.")
        return None

    images_dir = aptos_dir / "train_images"
    if not images_dir.is_dir():
        for sub in aptos_dir.iterdir():
            if sub.is_dir() and "train" in sub.name.lower():
                images_dir = sub
                break

    df = pd.read_csv(labels_path)
    id_col = "id_code" if "id_code" in df.columns else "image_id"
    label_col = "diagnosis" if "diagnosis" in df.columns else "dr_grade"

    out_images = aptos_dir / "images"
    out_images.mkdir(exist_ok=True)
    rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Staging APTOS"):
        img_id = str(row[id_col])
        src = None
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = images_dir / f"{img_id}{ext}"
            if candidate.is_file():
                src = candidate
                break
        if src is None:
            continue

        dest = out_images / f"aptos_{img_id}.png"
        if not dest.is_file():
            Image.open(src).convert("RGB").save(dest)

        rows.append(
            {
                "image_id": f"aptos_{img_id}",
                "patient_id": f"aptos_{img_id}",
                "source": "aptos",
                "dr_grade": int(row[label_col]),
            }
        )
        if max_images and len(rows) >= max_images:
            break

    manifest = aptos_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print(f"Staged {len(rows)} APTOS images")
    return manifest


def merge_manifests(raw_dir: Path, manifests: list[Path]) -> Path:
    """Merge per-source manifest CSV files into data/raw/combined_manifest.csv."""
    frames = [pd.read_csv(path) for path in manifests if path and path.is_file()]
    if not frames:
        raise FileNotFoundError("No manifest files to merge")

    combined = pd.concat(frames, ignore_index=True)
    combined_path = raw_dir / "combined_manifest.csv"
    combined.to_csv(combined_path, index=False)
    return combined_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public fundus datasets")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--skip-odir", action="store_true")
    parser.add_argument("--aptos", action="store_true", help="Also fetch APTOS from Kaggle")
    parser.add_argument("--max-odir", type=int, default=None)
    parser.add_argument("--max-aptos", type=int, default=None)
    args = parser.parse_args()

    root = project_root()
    raw_dir = root / args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_json = root / "data" / "manifest.json"

    manifests: list[Path] = []

    if not args.skip_odir:
        odir_dir = raw_dir / "odir"
        odir_manifest = fetch_odir_huggingface(odir_dir, max_samples=args.max_odir)
        manifests.append(odir_manifest)
        _write_manifest(
            manifest_json,
            {
                "id": "odir_hf",
                "dataset": ODIR_HF_DATASET,
                "license_note": ODIR_LICENSE_NOTE,
                "images": int(pd.read_csv(odir_manifest).shape[0]),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    if args.aptos:
        aptos_manifest = fetch_aptos_kaggle(raw_dir, max_images=args.max_aptos)
        if aptos_manifest:
            manifests.append(aptos_manifest)
            _write_manifest(
                manifest_json,
                {
                    "id": "aptos_kaggle",
                    "dataset": APTOS_KAGGLE_SLUG,
                    "images": int(pd.read_csv(aptos_manifest).shape[0]),
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            )

    if manifests:
        combined = merge_manifests(raw_dir, manifests)
        print(f"Combined manifest: {combined}")
    else:
        print("Nothing fetched.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()