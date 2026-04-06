import os
import shutil
import random
from pathlib import Path
import argparse

def split_dataset(input_dir, output_dir, val_pct=0.2, seed=42):
    """
    Splits a dataset with class subfolders into train/val folders.
    
    Example expected input:
        input_dir/
            cardboard/
            glass/
            metal/
            paper/
            plastic/
            trash/
    
    Output:
        output_dir/
            train/
                cardboard/
                glass/
                ...
            val/
                cardboard/
                glass/
                ...
    """
    random.seed(seed)

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Validate input
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    
    # Create output directories
    for split in ["train", "val"]:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    # Go through each class folder
    for class_dir in input_dir.iterdir():
        if not class_dir.is_dir():
            continue
        
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        random.shuffle(images)

        if len(images) == 0:
            print(f"⚠️ No images found in class folder: {class_dir.name}")
            continue

        split_idx = int(len(images) * (1 - val_pct))
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        # Create class subfolders in output
        (output_dir / "train" / class_dir.name).mkdir(parents=True, exist_ok=True)
        (output_dir / "val" / class_dir.name).mkdir(parents=True, exist_ok=True)

        # Copy files
        for img in train_imgs:
            shutil.copy(img, output_dir / "train" / class_dir.name / img.name)
        for img in val_imgs:
            shutil.copy(img, output_dir / "val" / class_dir.name / img.name)

        print(f"✅ {class_dir.name}: {len(train_imgs)} train, {len(val_imgs)} val")

    print("\n🎉 Done! Dataset split created in:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train/val folders")
    parser.add_argument("--input_dir", required=True, help="Folder containing class subfolders")
    parser.add_argument("--output_dir", default="./data", help="Where to save train/val folders")
    parser.add_argument("--val_pct", type=float, default=0.2, help="Percentage of images for validation")
    args = parser.parse_args()

    split_dataset(args.input_dir, args.output_dir, args.val_pct)
