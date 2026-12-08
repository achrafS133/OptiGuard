"""Extract APTOS (or other) archives into data/raw/."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract fundus dataset zip archives")
    parser.add_argument(
        "--zip",
        type=Path,
        default=project_root() / "data" / "raw" / "aptos2019.zip",
        help="Path to zip file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=project_root() / "data" / "raw" / "aptos2019",
        help="Extraction directory",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Opening {args.zip}...")
    try:
        with zipfile.ZipFile(args.zip, "r") as archive:
            print("Extracting files (this may take a while)...")
            archive.extractall(args.out)
        print(f"Success: extracted to {args.out}")
    except FileNotFoundError:
        print(f"Error: zip not found at {args.zip}")
    except zipfile.BadZipFile as exc:
        print(f"Error: invalid zip — {exc}")


if __name__ == "__main__":
    main()
