"""
Build data/raw/combined_manifest.csv from the Kaggle ODIR-5K dataset.

Typical notebook dataset:
  andrewmvd/ocular-disease-recognition-odir5k

Mount path example:
  /kaggle/input/ocular-disease-recognition-odir5k
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.utils.paths import project_root


def _find_file(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    return None


def _find_image_dir(root: Path) -> Path:
    candidates = (
        "preprocessed_images",
        "ODIR-5K/Training Images",
        "Training Images",
        "images",
    )
    for name in candidates:
        path = root / name
        if path.is_dir():
            return path
    for path in root.rglob("preprocessed_images"):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"Could not find image folder under {root}")


def build_manifest(kaggle_input: Path, output_manifest: Path) -> int:
    csv_path = _find_file(kaggle_input, ("full_df.csv", "data.csv"))
    if csv_path is None:
        raise FileNotFoundError(f"No full_df.csv under {kaggle_input}")

    image_dir = _find_image_dir(kaggle_input)
    df = pd.read_csv(csv_path)

    id_col = "ID" if "ID" in df.columns else "id"
    fundus_cols = [
        ("left", "Left-Fundus"),
        ("right", "Right-Fundus"),
    ]

    rows = []
    for _, record in tqdm(df.iterrows(), total=len(df), desc="Manifest"):
        patient_id = str(record[id_col])
        dr = int(record.get("D", 0))
        glaucoma = int(record.get("G", 0))
        cataract = int(record.get("C", 0))

        for side, column in fundus_cols:
            if column not in record or pd.isna(record[column]):
                continue
            filename = str(record[column]).strip()
            src = image_dir / filename
            if not src.is_file():
                src = image_dir / Path(filename).name
            if not src.is_file():
                continue
            image_id = f"odir_{patient_id}_{side}"
            rows.append(
                {
                    "image_id": image_id,
                    "patient_id": patient_id,
                    "source": "odir_kaggle",
                    "image_path": str(src),
                    "dr_grade": dr,
                    "glaucoma": glaucoma,
                    "cataract": cataract,
                }
            )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_manifest, index=False)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ODIR Kaggle input for OptiGuard")
    parser.add_argument(
        "--kaggle-input",
        type=str,
        default="/kaggle/input/ocular-disease-recognition-odir5k",
        help="Mounted Kaggle dataset directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/combined_manifest.csv",
    )
    args = parser.parse_args()

    root = project_root()
    count = build_manifest(Path(args.kaggle_input), root / args.output)
    print(f"Wrote {count} rows to {root / args.output}")


if __name__ == "__main__":
    main()