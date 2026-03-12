"""
FER2013 Dataset Preparation Script for RAPT-CLIP.

Downloads FER2013 from Kaggle via kagglehub, copies it into
./dataset/FER2013/, and generates annotation files + face bounding box JSON
compatible with the existing VideoDataset pipeline.

Usage:
    python prepare_fer2013.py
"""

import os
import json
import shutil
import glob
from PIL import Image

import kagglehub


# ============ Configuration ============
DATASET_SLUG = "msambare/fer2013"
TARGET_DIR = os.path.join("dataset", "FER2013")
ANNOTATION_DIR = os.path.join(TARGET_DIR, "annotation")
BBOX_DIR = os.path.join(TARGET_DIR, "bounding_box")

# FER2013 class names -> 1-based labels (matching VideoRecord convention)
CLASS_MAP = {
    "angry": 1,
    "disgust": 2,
    "fear": 3,
    "happy": 4,
    "neutral": 5,
    "sad": 6,
    "surprise": 7,
}


def download_dataset():
    """Download FER2013 using kagglehub and return the local path."""
    print("Downloading FER2013 dataset from Kaggle...")
    path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"Dataset downloaded to: {path}")
    return path


def copy_dataset(src_path):
    """Copy the downloaded dataset into the project's dataset directory."""
    # The kagglehub download gives us a path; the actual data is inside
    # Look for train/ and test/ directories
    train_src = None
    test_src = None

    for root, dirs, files in os.walk(src_path):
        if "train" in dirs:
            train_src = os.path.join(root, "train")
        if "test" in dirs:
            test_src = os.path.join(root, "test")
        if train_src and test_src:
            break

    if not train_src or not test_src:
        raise FileNotFoundError(
            f"Could not find 'train' and 'test' directories in {src_path}. "
            f"Contents: {os.listdir(src_path)}"
        )

    train_dst = os.path.join(TARGET_DIR, "train")
    test_dst = os.path.join(TARGET_DIR, "test")

    if os.path.exists(train_dst):
        print(f"Train directory already exists at {train_dst}, skipping copy.")
    else:
        print(f"Copying train data: {train_src} -> {train_dst}")
        shutil.copytree(train_src, train_dst)

    if os.path.exists(test_dst):
        print(f"Test directory already exists at {test_dst}, skipping copy.")
    else:
        print(f"Copying test data: {test_src} -> {test_dst}")
        shutil.copytree(test_src, test_dst)

    print("Dataset copied successfully.")


def generate_annotations():
    """
    Generate annotation files for train and test splits.

    Format per line: <relative_path> <num_frames> <label>
    - relative_path: path relative to root_dir (e.g., FER2013/train/angry/img001.png)
    - num_frames: always 1 for single images
    - label: 1-based class index
    """
    os.makedirs(ANNOTATION_DIR, exist_ok=True)

    for split in ["train", "test"]:
        split_dir = os.path.join(TARGET_DIR, split)
        annotation_file = os.path.join(ANNOTATION_DIR, f"{split}.txt")
        lines = []

        for class_name, label in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"Warning: {class_dir} not found, skipping.")
                continue

            images = sorted(glob.glob(os.path.join(class_dir, "*")))
            for img_path in images:
                if not img_path.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                # Relative path from the root_dir (which will be ./dataset/)
                rel_path = os.path.relpath(img_path, "dataset")
                lines.append(f"{rel_path} 1 {label}")

        with open(annotation_file, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Generated {annotation_file} with {len(lines)} entries.")

    # Also create a val.txt (use test as val for FER2013, or split train)
    # For simplicity, use test set as both val and test
    test_annot = os.path.join(ANNOTATION_DIR, "test.txt")
    val_annot = os.path.join(ANNOTATION_DIR, "val.txt")
    shutil.copy(test_annot, val_annot)
    print(f"Copied {test_annot} -> {val_annot} (using test as validation)")


def generate_face_bbox_json():
    """
    Generate face bounding box JSON.

    Since FER2013 images are already face-only crops (48x48),
    the bounding box covers the entire image.
    Format: { "FER2013/split/class/image_name_without_ext": { "0.jpg": [0, 0, w, h] } }
    
    Note: The dataloader uses frame_key "0.jpg" for single-image datasets (frame index 0).
    """
    os.makedirs(BBOX_DIR, exist_ok=True)
    face_boxes = {}

    for split in ["train", "test"]:
        split_dir = os.path.join(TARGET_DIR, split)

        for class_name in sorted(CLASS_MAP.keys()):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            images = sorted(glob.glob(os.path.join(class_dir, "*")))
            for img_path in images:
                if not img_path.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                # Get image dimensions
                try:
                    with Image.open(img_path) as img:
                        w, h = img.size
                except Exception as e:
                    print(f"Warning: Could not open {img_path}: {e}")
                    w, h = 48, 48  # Default FER2013 size

                # Key: relative path without extension (matching dataloader lookup)
                rel_path = os.path.relpath(img_path, "dataset")
                video_key = os.path.splitext(rel_path)[0]

                face_boxes[video_key] = {
                    "0.jpg": [0, 0, w, h]  # Full image as face box
                }

    bbox_file = os.path.join(BBOX_DIR, "face.json")
    with open(bbox_file, "w") as f:
        json.dump(face_boxes, f)

    print(f"Generated {bbox_file} with {len(face_boxes)} entries.")


def print_summary():
    """Print a summary of the generated dataset."""
    print("\n" + "=" * 60)
    print("FER2013 Dataset Preparation Complete!")
    print("=" * 60)

    for split in ["train", "test"]:
        annot_file = os.path.join(ANNOTATION_DIR, f"{split}.txt")
        if os.path.exists(annot_file):
            with open(annot_file) as f:
                lines = f.readlines()
            print(f"\n{split.upper()} set: {len(lines)} images")

            # Count per class
            class_counts = {}
            for line in lines:
                parts = line.strip().split()
                label = int(parts[-1])
                class_name = [k for k, v in CLASS_MAP.items() if v == label][0]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            for cls, count in sorted(class_counts.items()):
                print(f"  {cls}: {count}")

    print(f"\nAnnotation dir: {ANNOTATION_DIR}")
    print(f"BBox dir: {BBOX_DIR}")
    print(f"\nYou can now train with:")
    print(f"  bash train_sh/train_fer2013.sh")


if __name__ == "__main__":
    # Step 1: Download
    downloaded_path = download_dataset()

    # Step 2: Copy to project
    copy_dataset(downloaded_path)

    # Step 3: Generate annotations
    generate_annotations()

    # Step 4: Generate face bounding box JSON
    generate_face_bbox_json()

    # Step 5: Summary
    print_summary()
