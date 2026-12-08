"""
Prepare fundus datasets for OptiGuard training.

Supports APTOS-style CSVs, unified manifest.csv, and ODIR multi-task labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data.preprocessing import FundusPreprocessor
from src.data.public_sources import tasks_from_odir_label
from src.data.task_labels import detect_labeled_tasks
from src.utils.paths import project_root


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_input_table(raw_dir: Path) -> Tuple[pd.DataFrame, Path, Optional[Path]]:
    """Locate labels/manifest and optional images root."""
    candidates = [
        raw_dir / "combined_manifest.csv",
        raw_dir / "manifest.csv",
        raw_dir / "train.csv",
        raw_dir / "labels.csv",
        raw_dir / "odir" / "manifest.csv",
    ]
    labels_file = next((p for p in candidates if p.is_file()), None)
    if labels_file is None:
        raise FileNotFoundError(
            f"No manifest or labels CSV found under {raw_dir}. "
            "Run scripts/fetch_public_data.py first."
        )

    df = pd.read_csv(labels_file)

    images_dir = None
    for name in (
        "images",
        "train_images",
        "odir/images",
        "aptos/images",
    ):
        candidate = raw_dir / name
        if candidate.is_dir():
            images_dir = candidate
            break

    if "image_path" in df.columns:
        return df, labels_file, images_dir

    id_col = "image_id" if "image_id" in df.columns else "id_code"
    if id_col not in df.columns:
        id_col = "id_code"

    rows = []
    search_roots = [images_dir, raw_dir] if images_dir else [raw_dir]
    for _, row in df.iterrows():
        img_id = str(row[id_col])
        found = None
        for root in search_roots:
            if root is None:
                continue
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = root / f"{img_id}{ext}"
                if candidate.is_file():
                    found = candidate
                    break
            if found:
                break
        if found is None:
            continue
        record = row.to_dict()
        record["image_id"] = img_id
        record["image_path"] = str(found)
        rows.append(record)

    if not rows:
        raise ValueError(f"No resolvable images for {labels_file}")

    return pd.DataFrame(rows), labels_file, images_dir


def enrich_task_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure dr_grade, glaucoma, cataract columns exist."""
    out = df.copy()

    if "patient_id" not in out.columns:
        out["patient_id"] = out["image_id"].astype(str)

    if "odir_label" in out.columns:
        for idx, row in out.iterrows():
            tasks = tasks_from_odir_label(str(row["odir_label"]))
            for key, value in tasks.items():
                out.at[idx, key] = value

    if "diagnosis" in out.columns and "dr_grade" not in out.columns:
        out["dr_grade"] = out["diagnosis"].astype(int)

    for col in ("dr_grade", "glaucoma", "cataract"):
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    return out


def aggregate_patients(df: pd.DataFrame) -> pd.DataFrame:
    """
    For multi-eye data, keep all images but ensure patient-level positivity
    is reflected on every image from that patient (max per task).
    """
    task_cols = [c for c in ("dr_grade", "glaucoma", "cataract") if c in df.columns]
    if not task_cols:
        return df

    grouped = df.groupby("patient_id", dropna=False)[task_cols].max().reset_index()
    merged = df.drop(columns=task_cols, errors="ignore").merge(grouped, on="patient_id", how="left")
    return merged


def filter_quality(df: pd.DataFrame, preprocessor: FundusPreprocessor) -> pd.DataFrame:
    """Drop low-quality fundus images using blur/brightness heuristics."""
    kept = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Quality filter"):
        path = Path(row["image_path"])
        image = cv2.imread(str(path))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        quality = preprocessor.check_quality(image)
        if quality["is_acceptable"]:
            kept.append(row.to_dict())
    return pd.DataFrame(kept)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove identical images by SHA-256."""
    seen: Dict[str, str] = {}
    unique_rows = []
    for _, row in df.iterrows():
        path = Path(row["image_path"])
        digest = file_sha256(path)
        if digest in seen:
            continue
        seen[digest] = row["image_id"]
        row_dict = row.to_dict()
        row_dict["content_hash"] = digest
        unique_rows.append(row_dict)
    return pd.DataFrame(unique_rows)


def patient_stratify_key(row: pd.Series) -> str:
    """Stratification key for patient-level splits (primary task = DR if present)."""
    if "dr_grade" in row and pd.notna(row["dr_grade"]):
        if int(row["dr_grade"]) > 1:
            return f"dr_{min(int(row['dr_grade']), 4)}"
        return f"dr_{int(row['dr_grade'])}"
    if "glaucoma" in row and int(row.get("glaucoma", 0)) == 1:
        return "glaucoma_pos"
    if "cataract" in row and int(row.get("cataract", 0)) == 1:
        return "cataract_pos"
    return "normal"


def split_by_patient(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    patients = (
        df.groupby("patient_id")
        .first()
        .reset_index()
        .copy()
    )
    patients["strat_key"] = patients.apply(patient_stratify_key, axis=1)

    if patients["strat_key"].nunique() < 2:
        stratify = None
    else:
        counts = patients["strat_key"].value_counts()
        stratify = patients["strat_key"] if counts.min() >= 2 else None

    train_patients, test_patients = train_test_split(
        patients["patient_id"],
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify,
    )

    train_val_df = patients[patients["patient_id"].isin(train_patients)]
    if stratify is not None:
        stratify_train = train_val_df["strat_key"]
        if stratify_train.value_counts().min() < 2:
            stratify_train = None
    else:
        stratify_train = None

    relative_val = val_ratio / (train_ratio + val_ratio)
    train_ids, val_ids = train_test_split(
        train_val_df["patient_id"],
        test_size=relative_val,
        random_state=random_state,
        stratify=stratify_train,
    )

    train_df = df[df["patient_id"].isin(train_ids)].copy()
    val_df = df[df["patient_id"].isin(val_ids)].copy()
    test_df = df[df["patient_id"].isin(test_patients)].copy()
    return train_df, val_df, test_df


def export_split(
    split_name: str,
    split_df: pd.DataFrame,
    output_dir: Path,
    preprocessor: Optional[FundusPreprocessor],
) -> None:
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    labels = []

    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Export {split_name}"):
        src = Path(row["image_path"])
        dst = split_dir / f"{row['image_id']}.png"

        if preprocessor:
            image = cv2.imread(str(src))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            processed = preprocessor.process(image)
            processed_bgr = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(dst), processed_bgr)
        else:
            shutil.copy2(src, dst)

        label_row = {"image_id": row["image_id"], "patient_id": row["patient_id"]}
        for col in ("dr_grade", "glaucoma", "cataract", "source", "odir_label"):
            if col in row and pd.notna(row[col]):
                label_row[col] = row[col]
        if "diagnosis" in row and "dr_grade" not in label_row:
            label_row["dr_grade"] = int(row["diagnosis"])
        labels.append(label_row)

    labels_df = pd.DataFrame(labels)
    labels_df.to_csv(output_dir / f"{split_name}_labels.csv", index=False)
    print(f"{split_name}: {len(labels_df)} images -> {split_dir}")


def create_splits(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    preprocess: bool = True,
    quality_filter: bool = True,
    dedup: bool = True,
    random_state: int = 42,
) -> Dict[str, List[str]]:
    print("=" * 60)
    print("OptiGuard AI - Data Preparation")
    print("=" * 60)

    df, source_file, _ = find_input_table(raw_dir)
    print(f"Loaded {len(df)} rows from {source_file}")

    df = enrich_task_columns(df)
    df = aggregate_patients(df)

    preprocessor = FundusPreprocessor() if (preprocess or quality_filter) else None

    if quality_filter and preprocessor is not None:
        before = len(df)
        df = filter_quality(df, preprocessor)
        print(f"Quality filter: {before} -> {len(df)}")
    if dedup:
        before = len(df)
        df = deduplicate(df)
        print(f"Deduplication: {before} -> {len(df)}")

    train_df, val_df, test_df = split_by_patient(
        df, train_ratio, val_ratio, test_ratio, random_state
    )
    print(
        f"Splits (patients): train={train_df['patient_id'].nunique()}, "
        f"val={val_df['patient_id'].nunique()}, test={test_df['patient_id'].nunique()}"
    )

    prep = preprocessor if preprocess else None
    for name, split in (("train", train_df), ("val", val_df), ("test", test_df)):
        export_split(name, split, output_dir, prep)

    train_labels_path = output_dir / "train_labels.csv"
    active_tasks = detect_labeled_tasks(train_labels_path)
    print(f"Active tasks in labels: {active_tasks}")

    stats = {
        "source_file": str(source_file),
        "active_tasks": active_tasks,
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
    }
    stats_path = output_dir / "prepare_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Stats written to {stats_path}")
    print("=" * 60)
    return active_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fundus datasets")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--no-preprocess", action="store_true")
    parser.add_argument("--no-quality-filter", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    root = project_root()
    create_splits(
        raw_dir=root / args.raw_dir,
        output_dir=root / args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=1.0 - args.train_ratio - args.val_ratio,
        preprocess=not args.no_preprocess,
        quality_filter=not args.no_quality_filter,
        dedup=not args.no_dedup,
    )


if __name__ == "__main__":
    main()