"""ЛР2: створення малого датасету construction-ppe-small з повного Construction-PPE.

Приклади:
    python scripts/create_construction_ppe_subset.py
    python scripts/create_construction_ppe_subset.py --train 50 --val 20 --test 20 --overwrite

Якщо в повному датасеті немає окремої підмножини test (актуальна версія
Construction-PPE містить лише train/val), test формується з тих зображень val,
які не потрапили у val-subset, тобто вибірки не перетинаються.
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Create Construction-PPE small subset")
    p.add_argument("--source", default="datasets/construction-ppe")
    p.add_argument("--target", default="datasets/construction-ppe-small")
    p.add_argument("--train", type=int, default=100)
    p.add_argument("--val", type=int, default=30)
    p.add_argument("--test", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMG_EXT)


def copy_pairs(images, src_root: Path, src_split: str, dst_root: Path, dst_split: str):
    (dst_root / "images" / dst_split).mkdir(parents=True, exist_ok=True)
    (dst_root / "labels" / dst_split).mkdir(parents=True, exist_ok=True)
    missing = 0
    for img in images:
        shutil.copy2(img, dst_root / "images" / dst_split / img.name)
        lbl = src_root / "labels" / src_split / f"{img.stem}.txt"
        dst_lbl = dst_root / "labels" / dst_split / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl)
        else:  # зображення без об'єктів -> порожній label-файл
            dst_lbl.write_text("")
            missing += 1
    return missing


def main():
    args = parse_args()
    src, dst = Path(args.source), Path(args.target)
    if not (src / "data.yaml").exists():
        raise SystemExit(f"Не знайдено {src}/data.yaml — спочатку завантажте повний датасет")
    if dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{dst} вже існує. Використайте --overwrite")
        shutil.rmtree(dst)

    rnd = random.Random(args.seed)
    src_cfg = yaml.safe_load((src / "data.yaml").read_text())

    train_pool = list_images(src / "images" / "train")
    val_pool = list_images(src / "images" / "val")
    test_pool = list_images(src / "images" / "test")
    rnd.shuffle(train_pool)
    rnd.shuffle(val_pool)
    rnd.shuffle(test_pool)

    plan = {"train": (train_pool[: args.train], "train"), "val": (val_pool[: args.val], "val")}
    if test_pool:
        plan["test"] = (test_pool[: args.test], "test")
    else:
        rest = val_pool[args.val:]
        if len(rest) < args.test:
            raise SystemExit("Недостатньо зображень val для формування test")
        plan["test"] = (rest[: args.test], "val")
        print("У повному датасеті немає test — test сформовано з невикористаних зображень val")

    for split, (images, src_split) in plan.items():
        if len(images) == 0:
            raise SystemExit(f"Порожня підмножина {split}")
        missing = copy_pairs(images, src, src_split, dst, split)
        print(f"{split:5s}: {len(images):4d} images (без розмітки: {missing})")

    cfg = {
        "path": str(dst),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": src_cfg["names"],
    }
    (dst / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"Створено {dst}/data.yaml ({len(cfg['names'])} класів)")


if __name__ == "__main__":
    main()
