
from pathlib import Path
from collections import Counter, defaultdict
import random
import os
import shutil
import hashlib
import yaml
import cv2
import numpy as np
import albumentations as A

# ==========================================================
# CONFIGURATION
# ==========================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SOURCE = Path("data/raw")
OUTPUT = Path(os.environ.get("AURANAV_OUTPUT", "data/processed/auranav_balanced"))

TARGET_COUNT = 475
MAX_TARGET_COUNT = 500
MAX_AUG_PER_IMAGE = 4
MAX_RETRIES = 10

# Maximum extra annotations allowed for majority classes.
MAJORITY_GROWTH_LIMIT = 0.02

DROP_CLASSES = {"bird", "cat"}

OLD_NAMES = yaml.safe_load((SOURCE / "data.yaml").read_text(encoding="utf-8"))["names"]
if len(OLD_NAMES) != 27:
    raise ValueError("data/raw/data.yaml must define exactly 27 original classes")

MAJORITY_NAMES = {
    "bollard", "car", "crosswalk",
    "pothole", "person", "traffic light"
}

# ==========================================================
# 1. CLASS CONSOLIDATION
# ==========================================================

NEW_NAMES = [
    n for n in OLD_NAMES
    if n not in DROP_CLASSES
    and n not in {"stairs", "up stairs", "down stairs"}
]

NEW_NAMES.append("stairs")
EXPECTED_NEW_NAMES = [
    "bad road", "bench", "bicycle", "bollard", "bus", "car",
    "crosswalk", "dog", "fence barrier", "fire hydrant", "motorcycle",
    "parking meter", "person", "pole", "pothole", "scooter", "stop sign",
    "traffic cone", "traffic light", "trash bin", "tree", "truck", "stairs",
]
if NEW_NAMES != EXPECTED_NEW_NAMES:
    raise ValueError("Raw data.yaml order does not produce the required final class order")

NEW_ID = {name: i for i, name in enumerate(NEW_NAMES)}

OLD_TO_NEW = {}

for old_id, name in enumerate(OLD_NAMES):

    if name in DROP_CLASSES:
        OLD_TO_NEW[old_id] = None

    elif name in {"stairs", "up stairs", "down stairs"}:
        OLD_TO_NEW[old_id] = NEW_ID["stairs"]

    else:
        OLD_TO_NEW[old_id] = NEW_ID[name]

print("New classes:", len(NEW_NAMES))
for i, name in enumerate(NEW_NAMES):
    print(i, name)

# ==========================================================
# 2. VALIDATE YOLO LABELS
# ==========================================================

def read_original_labels(path):

    boxes = []
    labels = []

    if not path.exists():
        raise FileNotFoundError(f"Missing label file: {path}")

    for line in path.read_text().splitlines():

        parts = line.split()

        if len(parts) not in {5, 11}:
            raise ValueError(f"Invalid annotation field count in {path}: {line}")

        try:
            old_id = int(parts[0])
            coords = list(map(float, parts[1:]))
            if len(parts) == 11:
                if coords[:2] != coords[-2:]:
                    raise ValueError("unsupported polygon (must be closed)")
                xs, ys = coords[0::2], coords[1::2]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                coords = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

            if old_id not in OLD_TO_NEW:
                raise ValueError(f"Unknown class ID {old_id}")

            if OLD_TO_NEW[old_id] is None:
                continue

            if not np.isfinite(coords).all():
                raise ValueError("non-finite bounding box")

            
            x, y, w, h = coords

            if not (0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid bounding box dimensions")
            
            # Convert YOLO center format into corner coordinates.
            x1 = max(0.0, x - w / 2)
            y1 = max(0.0, y - h / 2)
            x2 = min(1.0, x + w / 2)
            y2 = min(1.0, y + h / 2)

            # Reject boxes with no visible area.
            if x2 <= x1 or y2 <= y1:
                raise ValueError("bounding box has no visible area after clipping")
            
            # Convert back to YOLO normalized center format.
            x = (x1 + x2) / 2
            y = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1

            new_id = OLD_TO_NEW[old_id]

            boxes.append([x, y, w, h])
            labels.append(new_id)


        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"Invalid annotation in {path}: {line}"
            ) from exc

    return boxes, labels

def read_processed_labels(path):

    boxes = []
    labels = []

    if not path.exists():
        raise FileNotFoundError(f"Missing label file: {path}")

    for line in path.read_text().splitlines():

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid processed annotation in {path}: {line}")

        cls = int(parts[0])
        box = list(map(float, parts[1:]))

        if not 0 <= cls < len(NEW_NAMES):
            raise ValueError(
                f"Invalid processed class ID {cls} in {path}"
            )

        if not np.isfinite(box).all():
            raise ValueError(f"Non-finite bbox in {path}")

        x, y, w, h = box

        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"Invalid bbox center in {path}")

        if not (0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid bbox dimensions in {path}")

        x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
        x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate processed bbox in {path}")
        boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        labels.append(cls)

    return boxes, labels


# ==========================================================
# 3. CREATE PROCESSED DATASET
# ==========================================================

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename or remove it "
        "after checking its contents before rerunning."
    )

for split in ["train", "valid", "test"]:

    src_images = SOURCE / split / "images"
    src_labels = SOURCE / split / "labels"

    dst_images = OUTPUT / split / "images"
    dst_labels = OUTPUT / split / "labels"

    if not src_images.exists() or not src_labels.exists():
        raise FileNotFoundError(
            f"Missing images or labels for split: {split}"
        )

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    image_files = [
        p for p in src_images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    for image_path in image_files:

        label_path = src_labels / f"{image_path.stem}.txt"

        boxes, labels = read_original_labels(label_path)

        shutil.copy2(
            image_path,
            dst_images / image_path.name
        )

        out_label = dst_labels / f"{image_path.stem}.txt"

        with out_label.open("w") as f:
            for cls, box in zip(labels, boxes):
                f.write(
                    f"{cls} "
                    + " ".join(f"{v:.6f}" for v in box)
                    + "\n"
                )

    print(f"{split}: {len(image_files)} original images copied")

# ==========================================================
# Pre-augmentation mapping audit against the raw YAML and all three source splits.
import csv
RAW_AUDIT_COUNTS = {split: Counter() for split in ("train", "valid", "test")}
RAW_MAPPED_COUNTS = {split: Counter() for split in ("train", "valid", "test")}
for old_id, name in enumerate(OLD_NAMES):
    expected = None if name in DROP_CLASSES else NEW_ID["stairs"] if name in {"stairs", "up stairs", "down stairs"} else NEW_ID[name]
    if OLD_TO_NEW[old_id] != expected:
        raise ValueError(f"Invalid class mapping for original class {old_id}: {name}")
for split in RAW_AUDIT_COUNTS:
    label_dir = SOURCE / split / "labels"
    for original_path in sorted(label_dir.glob("*.txt")):
        read_original_labels(original_path)  # strict validation before augmentation
        for line in original_path.read_text(encoding="utf-8").splitlines():
            old_id = int(line.split()[0])
            RAW_AUDIT_COUNTS[split][old_id] += 1
            mapped_id = OLD_TO_NEW[old_id]
            if mapped_id is not None:
                RAW_MAPPED_COUNTS[split][mapped_id] += 1
with (OUTPUT / "class_mapping_report.csv").open("w", newline="", encoding="utf-8") as mapping_file:
    mapping_writer = csv.writer(mapping_file)
    mapping_writer.writerow(["original_id", "original_class", "final_id", "final_class", "train_annotations", "valid_annotations", "test_annotations", "total_annotations", "disposition"])
    for old_id, name in enumerate(OLD_NAMES):
        mapped_id = OLD_TO_NEW[old_id]
        per_split = [RAW_AUDIT_COUNTS[split][old_id] for split in ("train", "valid", "test")]
        mapping_writer.writerow([old_id, name, "" if mapped_id is None else mapped_id, "excluded" if mapped_id is None else NEW_NAMES[mapped_id], *per_split, sum(per_split), "excluded by request" if mapped_id is None else "merged staircase" if name in {"stairs", "up stairs", "down stairs"} else "retained"])
# 4. AUGMENTATION PIPELINE
# ==========================================================

transform = A.Compose(
    [
        A.HorizontalFlip(p=0.35),

        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.45
        ),

        A.HueSaturationValue(
            hue_shift_limit=5,
            sat_shift_limit=12,
            val_shift_limit=12,
            p=0.30
        ),

        A.Affine(
            scale=(0.95, 1.05),
            translate_percent=(-0.03, 0.03),
            rotate=(-8, 8),
            shear=(-2, 2),
            border_mode=cv2.BORDER_CONSTANT,
            p=0.55
        ),

        A.OneOf(
            [
                A.MotionBlur(blur_limit=(3, 5), p=1),
                A.GaussNoise(var_limit=(5, 20), p=1)
            ],
            p=0.20
        )
    ],

    bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.4,
        min_area=4
    )
)

# ==========================================================
# 5. LOAD TRAINING IMAGES AND COUNT ANNOTATIONS
# ==========================================================

train_images = OUTPUT / "train" / "images"
train_labels = OUTPUT / "train" / "labels"

records = {}

class_counts = Counter()
image_counts = Counter()

for image_path in sorted(train_images.iterdir()):

    if image_path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png"
    }:
        continue

    label_path = train_labels / f"{image_path.stem}.txt"

    boxes, labels = read_processed_labels(label_path)

    records[image_path.stem] = {
        "image": image_path,
        "boxes": boxes,
        "labels": labels
    }

    class_counts.update(labels)
    image_counts.update(set(labels))

initial_counts = class_counts.copy()

MAJORITY_IDS = {
    NEW_ID[name]
    for name in MAJORITY_NAMES
    if name in NEW_ID
}

TARGET_IDS = {
    i for i, name in enumerate(NEW_NAMES)
    if class_counts[i] < TARGET_COUNT
}

majority_limits = {
    cid: max(
        1,
        int(class_counts[cid] * MAJORITY_GROWTH_LIMIT)
    )
    for cid in MAJORITY_IDS
}

majority_added = Counter()
augmentation_counts = Counter()
generated_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in train_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

print("\nInitial training annotation counts:")

for i, name in enumerate(NEW_NAMES):
    print(f"{name:22}: {class_counts[i]}")

# ==========================================================
# 6. SELECT CANDIDATE IMAGES
# ==========================================================

def candidate_images(target_id):

    candidates = []

    for stem, record in records.items():

        if augmentation_counts[stem] >= MAX_AUG_PER_IMAGE:
            continue

        labels = record["labels"]

        if target_id not in labels:
            continue

        majority_boxes = sum(
            1 for cid in labels
            if cid in MAJORITY_IDS
        )

        target_boxes = labels.count(target_id)

        majority_types = len(
            set(labels) & MAJORITY_IDS
        )

        # Images with fewer majority objects are preferred.
        score = (
            majority_boxes,
            majority_types,
            -target_boxes,
            stem
        )

        candidates.append((score, stem))

    candidates.sort(key=lambda item: item[0])

    return [stem for _, stem in candidates]


# ==========================================================
# 7. GENERATE SELECTIVE OFFLINE AUGMENTATIONS
# ==========================================================

augmented_total = 0
blocked_classes = set()

while True:

    deficits = {
        cid: TARGET_COUNT - class_counts[cid]
        for cid in TARGET_IDS
        if class_counts[cid] < TARGET_COUNT
        and cid not in blocked_classes
    }

    if not deficits:
        break

    # Process the rarest class first.
    target_id = min(
        deficits,
        key=lambda cid: (
            class_counts[cid],
            NEW_NAMES[cid]
        )
    )

    candidates = candidate_images(target_id)

    accepted = False

    for stem in candidates:

        record = records[stem]

        source_image = cv2.imread(
            str(record["image"])
        )

        if source_image is None:
            continue

        source_rgb = cv2.cvtColor(
            source_image,
            cv2.COLOR_BGR2RGB
        )

        for attempt in range(MAX_RETRIES):

            result = transform(
                image=source_rgb,
                bboxes=record["boxes"],
                class_labels=record["labels"]
            )

            new_boxes = result["bboxes"]
            new_labels = [
                int(x) for x in result["class_labels"]
            ]

            if not new_boxes:
                continue

            added = Counter(new_labels)

            # Must contribute to an underrepresented class.
            if not any(
                class_counts[cid] < TARGET_COUNT
                and added[cid] > 0
                for cid in TARGET_IDS
            ):
                continue

            # Avoid overshooting the class target.
            overshoot = any(
                class_counts[cid] + added[cid]
                > MAX_TARGET_COUNT
                for cid in TARGET_IDS
            )

            if overshoot:
                continue

            # Strict cap on majority-class growth.
            majority_exceeded = any(
                majority_added[cid] + added[cid]
                > majority_limits[cid]
                for cid in MAJORITY_IDS
            )

            if majority_exceeded:
                continue

            # Save generated image.
            augmented_total += 1

            aug_name = (
                f"{stem}__aug{augmentation_counts[stem] + 1}"
            )

            aug_image_path = (
                train_images / f"{aug_name}.jpg"
            )

            aug_label_path = (
                train_labels / f"{aug_name}.txt"
            )

            output_rgb = result["image"]

            output_bgr = cv2.cvtColor(
                output_rgb,
                cv2.COLOR_RGB2BGR
            )

            ok, encoded = cv2.imencode(".jpg", output_bgr)
            digest = hashlib.sha256(encoded.tobytes()).hexdigest() if ok else ""
            if not ok or digest in generated_hashes:
                continue

            if not cv2.imwrite(
                str(aug_image_path),
                output_bgr
            ):
                raise IOError(
                    f"Could not save {aug_image_path}"
                )

            with aug_label_path.open("w") as f:

                for cls, box in zip(new_labels, new_boxes):

                    f.write(
                        f"{cls} "
                        + " ".join(
                            f"{v:.6f}" for v in box
                        )
                        + "\n"
                    )

            generated_hashes.add(digest)
            class_counts.update(added)
            majority_added.update(
                {
                    cid: added[cid]
                    for cid in MAJORITY_IDS
                }
            )

            augmentation_counts[stem] += 1

            print(
                f"Generated {aug_name} | "
                f"target={NEW_NAMES[target_id]} | "
                f"added={dict(added)}"
            )

            accepted = True
            break

        if accepted:
            break

    if not accepted:
        blocked_classes.add(target_id)

        print(
            f"Could not reach target for "
            f"{NEW_NAMES[target_id]} with current constraints."
        )

# ==========================================================
# 8. GENERATE FINAL DATA YAML
# ==========================================================

data_yaml = {
    "path": str(OUTPUT.resolve()),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(NEW_NAMES),
    "names": NEW_NAMES
}

with (OUTPUT / "data.yaml").open("w") as f:
    yaml.safe_dump(
        data_yaml,
        f,
        sort_keys=False,
        allow_unicode=True
    )

# ==========================================================
# 9. SAVE BALANCING REPORT
# ==========================================================

print("\n" + "=" * 65)
print("FINAL AURANAV TRAINING DISTRIBUTION")
print("=" * 65)

report = []

for cid, name in enumerate(NEW_NAMES):

    initial = initial_counts[cid]
    final = class_counts[cid]
    added = final - initial

    row = {
        "class_id": cid,
        "class_name": name,
        "original_boxes": initial,
        "final_boxes": final,
        "added_boxes": added,
        "status": (
            "TARGET_REACHED"
            if final >= TARGET_COUNT
            else "BELOW_TARGET"
        )
    }

    report.append(row)

    print(
        f"{name:22} "
        f"{initial:5} -> {final:5} "
        f"(+{added})"
    )

import csv

with (OUTPUT / "balance_report.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=report[0].keys()
    )

    writer.writeheader()
    writer.writerows(report)

print("\nTotal generated images:", augmented_total)
print("Blocked classes:", [
    NEW_NAMES[cid] for cid in blocked_classes
])

print("Dataset ready:", OUTPUT.resolve())
print("YAML:", (OUTPUT / "data.yaml").resolve())

# Final file-based validation and reports.
FINAL_COUNTS = {split: Counter() for split in ("train", "valid", "test")}
FINAL_IMAGES = {}
FINAL_STEMS = {}
FINAL_HASHES = {}
validation_errors = []
augmented_count = 0
for split in FINAL_COUNTS:
    image_dir, label_dir = OUTPUT / split / "images", OUTPUT / split / "labels"
    image_files = [p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    label_files = list(label_dir.glob("*.txt"))
    image_map, label_map = {p.stem: p for p in image_files}, {p.stem: p for p in label_files}
    if set(image_map) != set(label_map):
        validation_errors.append(f"{split}: image-label associations do not match")
    source_stems = {p.stem for p in (SOURCE / split / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if not source_stems.issubset(image_map):
        validation_errors.append(f"{split}: original membership is missing")
    if split != "train" and set(image_map) != source_stems:
        validation_errors.append(f"{split}: unexpected augmented image")
    FINAL_IMAGES[split] = len(image_files)
    FINAL_STEMS[split] = set(image_map)
    FINAL_HASHES[split] = set()
    for stem, image_path in image_map.items():
        if "__aug" in stem:
            augmented_count += 1
        label_path = label_map.get(stem)
        if label_path is None:
            continue
        try:
            _, parsed_labels = read_processed_labels(label_path)
            FINAL_COUNTS[split].update(parsed_labels)
        except (ValueError, FileNotFoundError) as exc:
            validation_errors.append(str(exc))
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        FINAL_HASHES[split].add(digest)
        if "__aug" in stem and digest in generated_hashes - {hashlib.sha256(p.read_bytes()).hexdigest() for p in image_files if "__aug" not in p.stem}:
            validation_errors.append(f"Duplicate augmentation: {image_path.name}")
if FINAL_STEMS["train"] & FINAL_STEMS["valid"] or FINAL_STEMS["train"] & FINAL_STEMS["test"] or FINAL_STEMS["valid"] & FINAL_STEMS["test"]:
    validation_errors.append("Split stem leakage detected")
if FINAL_HASHES["train"] & FINAL_HASHES["valid"] or FINAL_HASHES["train"] & FINAL_HASHES["test"] or FINAL_HASHES["valid"] & FINAL_HASHES["test"]:
    validation_errors.append("Identical image bytes occur across splits")
with (OUTPUT / "balance_report.csv").open("w", newline="", encoding="utf-8") as balance_file:
    balance_writer = csv.writer(balance_file)
    balance_writer.writerow(["class_id", "class_name", "train_original", "train_final", "valid_original", "valid_final", "test_original", "test_final", "train_added", "status"])
    for class_id, class_name in enumerate(NEW_NAMES):
        original = [RAW_MAPPED_COUNTS[split][class_id] for split in ("train", "valid", "test")]
        final = [FINAL_COUNTS[split][class_id] for split in ("train", "valid", "test")]
        balance_writer.writerow([class_id, class_name, original[0], final[0], original[1], final[1], original[2], final[2], final[0] - original[0], "TARGET_REACHED" if final[0] >= TARGET_COUNT else "BELOW_TARGET"])
config = yaml.safe_load((OUTPUT / "data.yaml").read_text(encoding="utf-8"))
if config.get("nc") != 23 or config.get("names") != EXPECTED_NEW_NAMES:
    validation_errors.append("data.yaml class order/count mismatch")
for key in ("train", "val", "test"):
    if not (OUTPUT / config[key]).is_dir():
        validation_errors.append(f"data.yaml {key} path does not resolve")
if validation_errors:
    raise ValueError("Dataset validation failed:\
" + "\
".join(validation_errors))
validation_report = [
    "AURANAV dataset validation: PASS", "Exactly 23 classes; IDs 0-22",
    "Raw mapping read from data/raw/data.yaml and audited before augmentation",
    "Closed polygon labels converted to bounding boxes", "Bird and cat intentionally excluded",
    "Staircase classes merged", "Processed labels and boxes validated from files",
    "Image-label associations complete", "Validation/test unaugmented",
    "No duplicate generated images or split leakage", "data.yaml names and paths resolve",
    f"Augmented train images: {augmented_count}",
    "Image counts: " + ", ".join(f"{split}={FINAL_IMAGES[split]}" for split in FINAL_IMAGES),
]
for split in FINAL_COUNTS:
    validation_report.append(split + " final annotations: " + ", ".join(f"{name}={FINAL_COUNTS[split][i]}" for i, name in enumerate(NEW_NAMES)))
(OUTPUT / "dataset_validation_report.txt").write_text("\
".join(validation_report) + "\
", encoding="utf-8")