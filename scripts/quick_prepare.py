"""
Quick data preparation for folder-organized dataset.
"""
import os
import shutil
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random

# Configuration
RAW_DIR = Path("data/raw/dr_small/gaussian_filtered_images/gaussian_filtered_images")
OUTPUT_DIR = Path("data/processed")
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

# Class mapping
CLASS_MAP = {
    "No_DR": 0,
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3,
    "Proliferate_DR": 4,
}

def main():
    print("=" * 60)
    print("OphthalmoGuard AI - Data Preparation")
    print("=" * 60)
    
    # Collect all images
    all_samples = []
    
    for class_name, class_idx in CLASS_MAP.items():
        class_dir = RAW_DIR / class_name
        if class_dir.exists():
            for img_path in class_dir.glob("*.png"):
                all_samples.append({
                    "image_id": img_path.stem,
                    "image_path": str(img_path),
                    "dr_grade": class_idx,
                    "class_name": class_name,
                })
    
    df = pd.DataFrame(all_samples)
    print(f"\nTotal samples: {len(df)}")
    
    # Show distribution
    print("\n📊 Class Distribution:")
    for class_name, class_idx in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
        count = len(df[df["class_name"] == class_name])
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"   {class_name:15s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    # Create stratified splits
    print(f"\n✂️ Creating stratified splits...")
    
    train_val, test = train_test_split(
        df, test_size=TEST_RATIO, stratify=df["dr_grade"], random_state=RANDOM_STATE
    )
    
    adjusted_val = VAL_RATIO / (1 - TEST_RATIO)
    train, val = train_test_split(
        train_val, test_size=adjusted_val, stratify=train_val["dr_grade"], random_state=RANDOM_STATE
    )
    
    print(f"   Train: {len(train)} samples")
    print(f"   Val:   {len(val)} samples")
    print(f"   Test:  {len(test)} samples")
    
    # Create directories and copy files
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        split_dir = OUTPUT_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n📁 Copying {split_name} set...")
        labels = []
        
        for _, row in tqdm(split_df.iterrows(), total=len(split_df)):
            src = Path(row["image_path"])
            dst = split_dir / f"{row['image_id']}.png"
            
            if src.exists():
                shutil.copy2(src, dst)
                labels.append({
                    "image_id": row["image_id"],
                    "dr_grade": row["dr_grade"],
                })
        
        # Save labels
        labels_df = pd.DataFrame(labels)
        labels_df.to_csv(OUTPUT_DIR / f"{split_name}_labels.csv", index=False)
        print(f"   ✅ Saved {len(labels)} samples")
    
    print("\n" + "=" * 60)
    print("✅ Data preparation complete!")
    print(f"   Output: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
