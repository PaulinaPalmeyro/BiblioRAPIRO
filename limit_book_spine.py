"""Reduce book_spine al número máximo de muestras, conservando proporciones por split."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

MAX_SAMPLES = 2500
SEED = 42
DATASET_DIR = Path(__file__).resolve().parent / "datasets" / "book_spine"
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        path = images_dir / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def count_pairs(split_dir: Path) -> list[str]:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    stems = []
    for img in images_dir.iterdir():
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        if (labels_dir / f"{img.stem}.txt").exists():
            stems.append(img.stem)
    return sorted(stems)


def target_counts(stems_by_split: dict[str, list[str]], max_samples: int) -> dict[str, int]:
    total = sum(len(v) for v in stems_by_split.values())
    if total <= max_samples:
        return {k: len(v) for k, v in stems_by_split.items()}

    raw = {k: len(v) / total * max_samples for k, v in stems_by_split.items()}
    targets = {k: int(v) for k, v in raw.items()}
    remainder = max_samples - sum(targets.values())
    for split in sorted(SPLITS, key=lambda s: raw[s] - targets[s], reverse=True):
        if remainder <= 0:
            break
        targets[split] += 1
        remainder -= 1
    return targets


def main() -> None:
    rng = random.Random(SEED)
    stems_by_split = {split: count_pairs(DATASET_DIR / split) for split in SPLITS}
    total_before = sum(len(v) for v in stems_by_split.values())
    targets = target_counts(stems_by_split, MAX_SAMPLES)
    backup_dir = DATASET_DIR / "_excluded"
    removed_pairs = 0

    for split in SPLITS:
        stems = stems_by_split[split]
        keep_n = min(targets[split], len(stems))
        keep = set(rng.sample(stems, keep_n)) if keep_n < len(stems) else set(stems)

        images_dir = DATASET_DIR / split / "images"
        labels_dir = DATASET_DIR / split / "labels"
        out_images = backup_dir / split / "images"
        out_labels = backup_dir / split / "labels"

        for stem in stems:
            if stem in keep:
                continue
            img = find_image(images_dir, stem)
            label = labels_dir / f"{stem}.txt"
            for src in (img, label):
                if src is None or not src.exists():
                    continue
                dst_dir = out_labels if src.suffix == ".txt" else out_images
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst_dir / src.name))
            removed_pairs += 1

    total_after = sum(len(count_pairs(DATASET_DIR / split)) for split in SPLITS)
    print(f"Antes: {total_before} muestras")
    print(f"Objetivo: {MAX_SAMPLES} muestras")
    print(f"Después: {total_after} muestras")
    print("Por split:")
    for split in SPLITS:
        print(f"  {split}: {len(count_pairs(DATASET_DIR / split))} (objetivo {targets[split]})")
    if removed_pairs:
        print(f"Excluidas: {removed_pairs} pares en {backup_dir}")


if __name__ == "__main__":
    main()
