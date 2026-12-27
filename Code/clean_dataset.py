#!/usr/bin/env python3
"""Làm sạch bộ dữ liệu YOLO (Datasets/Ingredients.v1i.yolov11) theo mục 3.1 của docs/spec.md.

- Không xóa, di chuyển hay sửa tệp gốc trong Datasets/.
- Kiểm tra toàn vẹn ảnh, nhãn YOLO, mã lớp và tọa độ hộp.
- Quét rò rỉ dữ liệu liên tập (SHA-256, tên gốc, RGB 32×32, chuỗi thời gian).
- Áp dụng quyết định rà soát từ review.csv, gom nhóm nguồn bằng Union-Find.
- Xuất manifest.csv, groups.json, stats.json, size_stats.json và tùy chọn xuất bản sao đã làm sạch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from PIL import Image, ImageOps

SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TIMESTAMP_RE = re.compile(r"IMG_?(\d{8})_?(\d{6})", re.IGNORECASE)


@dataclass
class SampleRecord:
    image_id: str
    image_rel: str
    label_rel: str
    split: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    image_sha256: str
    label_sha256: str
    boxes: list[tuple[int, float, float, float, float]]


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_stem(image_id: str) -> str:
    name = image_id.split("/", 1)[1]
    return name.split(".rf.", 1)[0]


def parse_timestamp(image_id: str) -> datetime | None:
    m = TIMESTAMP_RE.search(base_stem(image_id))
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def parse_yolo_label(
    label_path: Path, num_classes: int
) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    errors: list[str] = []

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes, errors

    for line_no, raw in enumerate(text.splitlines(), start=1):
        parts = raw.strip().split()
        if len(parts) != 5:
            errors.append(f"{label_path}:{line_no}: cần 5 giá trị, nhận {len(parts)}")
            continue
        try:
            cls_float = float(parts[0])
            cls_id = int(cls_float)
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"{label_path}:{line_no}: giá trị không phải số")
            continue

        if cls_float != cls_id or not (0 <= cls_id < num_classes):
            errors.append(f"{label_path}:{line_no}: class_id không hợp lệ ({parts[0]})")
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            errors.append(f"{label_path}:{line_no}: tọa độ không hữu hạn")
            continue
        if w <= 0 or h <= 0:
            errors.append(f"{label_path}:{line_no}: w/h phải > 0")
            continue

        x1 = max(0.0, cx - w / 2.0)
        y1 = max(0.0, cy - h / 2.0)
        x2 = min(1.0, cx + w / 2.0)
        y2 = min(1.0, cy + h / 2.0)
        if x2 <= x1 or y2 <= y1:
            errors.append(f"{label_path}:{line_no}: hộp suy biến sau khi cắt biên [0,1]")
            continue

        boxes.append((cls_id, cx, cy, w, h))

    return boxes, errors


def load_dataset(dataset_dir: Path) -> tuple[list[SampleRecord], list[str], list[str]]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {yaml_path}")

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = list(cfg["names"])
    num_classes = len(names)

    records: list[SampleRecord] = []
    errors: list[str] = []

    for split in SPLITS:
        images_dir = dataset_dir / split / "images"
        labels_dir = dataset_dir / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            errors.append(f"Thiếu thư mục images/ hoặc labels/ trong {split}")
            continue

        image_files = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for img_path in image_files:
            image_id = f"{split}/{img_path.name}"
            image_rel = f"{split}/images/{img_path.name}"
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            label_rel = f"{split}/labels/{img_path.stem}.txt"

            if not lbl_path.exists():
                errors.append(f"Thiếu tệp nhãn cho {image_id}: {label_rel}")
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    width, height = im.size
                if width <= 0 or height <= 0:
                    raise ValueError("Kích thước ảnh không hợp lệ")
            except Exception as exc:
                errors.append(f"Ảnh lỗi {image_id}: {exc}")
                continue

            boxes, lbl_errors = parse_yolo_label(lbl_path, num_classes)
            errors.extend(lbl_errors)

            records.append(
                SampleRecord(
                    image_id=image_id,
                    image_rel=image_rel,
                    label_rel=label_rel,
                    split=split,
                    image_path=img_path,
                    label_path=lbl_path,
                    width=width,
                    height=height,
                    image_sha256=sha256_file(img_path),
                    label_sha256=sha256_file(lbl_path),
                    boxes=boxes,
                )
            )

    return records, names, errors


def compute_psnr(path_a: Path, path_b: Path, flipped: bool = False) -> float | None:
    with Image.open(path_a) as im_a, Image.open(path_b) as im_b:
        a = im_a.convert("RGB")
        b = im_b.convert("RGB")
        if flipped:
            b = ImageOps.mirror(b)
        if a.size != b.size:
            b = b.resize(a.size, Image.Resampling.BILINEAR)
        arr_a = np.asarray(a, dtype=np.float32)
        arr_b = np.asarray(b, dtype=np.float32)
    mse = float(np.mean((arr_a - arr_b) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def scan_leakage_candidates(
    records: list[SampleRecord],
    mse_threshold: float = 0.03,
    seq_seconds: int = 5,
) -> list[dict[str, object]]:
    """Quét ứng viên trùng / gần trùng / cùng cảnh giữa các tập."""
    by_id = {r.image_id: r for r in records}
    pairs: dict[tuple[str, str], dict[str, object]] = {}

    def add_pair(id1: str, id2: str, method: str, orientation: str = "direct", dist: float | None = None) -> None:
        a, b = sorted((id1, id2))
        if by_id[a].split == by_id[b].split:
            return
        entry = pairs.setdefault(
            (a, b),
            {
                "image_id_1": a,
                "image_id_2": b,
                "methods": set(),
                "orientation": orientation,
                "distance": dist,
            },
        )
        entry["methods"].add(method)
        if dist is not None and (entry["distance"] is None or dist < entry["distance"]):
            entry["distance"] = dist
            entry["orientation"] = orientation

    # 1. Trùng SHA-256
    by_sha: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in records:
        by_sha[r.image_sha256].append(r)
    for group in by_sha.values():
        if len(group) > 1:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    add_pair(group[i].image_id, group[j].image_id, "sha256")

    # 2. Trùng tên gốc trước .rf.
    by_stem: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in records:
        by_stem[base_stem(r.image_id)].append(r)
    for group in by_stem.values():
        if len(group) > 1:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    add_pair(group[i].image_id, group[j].image_id, "base_name")

    # 3. Chuỗi chụp theo thời gian trong tên tệp
    timed = [(ts, r) for r in records if (ts := parse_timestamp(r.image_id)) is not None]
    timed.sort(key=lambda x: x[0])
    for i in range(len(timed)):
        t1, r1 = timed[i]
        for j in range(i + 1, len(timed)):
            t2, r2 = timed[j]
            if (t2 - t1).total_seconds() > seq_seconds:
                break
            add_pair(r1.image_id, r2.image_id, "sequence")

    # 4. Ảnh thu nhỏ 32×32 RGB (bản gốc và lật ngang)
    thumbs: dict[str, np.ndarray] = {}
    thumbs_flip: dict[str, np.ndarray] = {}
    for r in records:
        with Image.open(r.image_path) as im:
            rgb = im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        thumbs[r.image_id] = arr.reshape(-1)
        thumbs_flip[r.image_id] = np.fliplr(arr).reshape(-1)

    split_records = {s: [r for r in records if r.split == s] for s in SPLITS}
    split_pairs = [("test", "valid"), ("test", "train"), ("valid", "train")]
    for s1, s2 in split_pairs:
        r1_list, r2_list = split_records[s1], split_records[s2]
        if not r1_list or not r2_list:
            continue
        m1 = np.stack([thumbs[r.image_id] for r in r1_list], axis=0)
        m2 = np.stack([thumbs[r.image_id] for r in r2_list], axis=0)
        m2_f = np.stack([thumbs_flip[r.image_id] for r in r2_list], axis=0)

        norm1 = np.sum(m1 * m1, axis=1, keepdims=True)
        norm2 = np.sum(m2 * m2, axis=1, keepdims=True).T
        d_sq = np.maximum(0.0, norm1 + norm2 - 2.0 * (m1 @ m2.T)) / m1.shape[1]
        d_sq_f = np.maximum(0.0, norm1 + np.sum(m2_f * m2_f, axis=1, keepdims=True).T - 2.0 * (m1 @ m2_f.T)) / m1.shape[1]

        for i, j in zip(*np.where(d_sq <= mse_threshold)):
            add_pair(r1_list[i].image_id, r2_list[j].image_id, "rgb32_direct", "direct", float(d_sq[i, j]))
        for i, j in zip(*np.where(d_sq_f <= mse_threshold)):
            add_pair(r1_list[i].image_id, r2_list[j].image_id, "rgb32_flip", "flip", float(d_sq_f[i, j]))

    results: list[dict[str, object]] = []
    for (id1, id2), info in pairs.items():
        psnr = compute_psnr(
            by_id[id1].image_path,
            by_id[id2].image_path,
            flipped=(info["orientation"] == "flip"),
        )
        results.append(
            {
                "image_id_1": id1,
                "image_id_2": id2,
                "methods": ";".join(sorted(info["methods"])),
                "orientation": info["orientation"],
                "distance": round(float(info["distance"]), 6) if info["distance"] is not None else "",
                "psnr": round(psnr, 2) if psnr is not None and math.isfinite(psnr) else "",
            }
        )

    results.sort(key=lambda x: (x["distance"] == "", x["distance"] if x["distance"] != "" else 999.0))
    return results


def load_review_decisions(review_csv: Path) -> list[dict[str, str]]:
    if not review_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp rà soát: {review_csv}")
    with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_manifest(
    records: list[SampleRecord],
    decisions: list[dict[str, str]],
    num_classes: int,
) -> tuple[list[dict[str, object]], dict[str, list[str]], dict[str, object], dict[str, object], str]:
    by_id = {r.image_id: r for r in records}
    uf = UnionFind(by_id.keys())
    drop_reasons: dict[str, str] = {}

    for row in decisions:
        id1 = row["image_id_1"].strip()
        id2 = row["image_id_2"].strip()
        decision = row["decision"].strip().lower()
        rep = row.get("representative", "").strip()

        if id1 not in by_id or id2 not in by_id:
            raise ValueError(f"Cặp {row.get('pair_id', '?')} tham chiếu ảnh không tồn tại: {id1}, {id2}")

        if decision in {"duplicate", "same_group", "group"}:
            uf.union(id1, id2)
            if decision == "duplicate":
                if rep not in {id1, id2}:
                    raise ValueError(
                        f"Cặp {row.get('pair_id', '?')} có representative không hợp lệ: {rep}"
                    )
                other = id2 if rep == id1 else id1
                drop_reasons[other] = f"duplicate_of:{rep}"
        elif decision in {"keep_separate", "separate", "false_positive"}:
            continue
        else:
            raise ValueError(f"Quyết định không hợp lệ ở cặp {row.get('pair_id', '?')}: {decision}")

    # Gán mã nhóm nguồn ổn định theo thứ tự từ điển
    members_by_root: dict[str, list[str]] = defaultdict(list)
    for img_id in sorted(by_id.keys()):
        members_by_root[uf.find(img_id)].append(img_id)

    sorted_groups = sorted(members_by_root.values(), key=lambda g: g[0])
    group_map: dict[str, list[str]] = {}
    id_to_group: dict[str, str] = {}
    group_split: dict[str, str] = {}

    for idx, members in enumerate(sorted_groups, start=1):
        gid = f"G{idx:05d}"
        group_map[gid] = members
        # Ưu tiên giữ test > valid > train
        chosen_split = min((by_id[m].split for m in members), key=lambda s: SPLIT_PRIORITY[s])
        group_split[gid] = chosen_split
        for m in members:
            id_to_group[m] = gid

    # Nếu bản đại diện của cặp trùng bị loại do bắc cầu, giữ lại bản có keep=True cuối cùng
    manifest_rows: list[dict[str, object]] = []
    for img_id in sorted(by_id.keys()):
        r = by_id[img_id]
        gid = id_to_group[img_id]
        keep = img_id not in drop_reasons
        classes = sorted({b[0] for b in r.boxes})
        manifest_rows.append(
            {
                "image_id": r.image_id,
                "image_rel": r.image_rel,
                "label_rel": r.label_rel,
                "image_sha256": r.image_sha256,
                "label_sha256": r.label_sha256,
                "source_group": gid,
                "old_split": r.split,
                "new_split": group_split[gid],
                "keep": keep,
                "drop_reason": drop_reasons.get(img_id, ""),
                "num_boxes": len(r.boxes),
                "classes": ";".join(str(c) for c in classes),
            }
        )

    # Kiểm tra bất biến: không có nhóm nguồn nào nằm ở 2 tập mới
    splits_per_group: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows:
        if row["keep"]:
            splits_per_group[str(row["source_group"])].add(str(row["new_split"]))
    leaked_groups = {g: s for g, s in splits_per_group.items() if len(s) > 1}
    if leaked_groups:
        raise RuntimeError(f"Phát hiện nhóm nguồn còn nằm ở nhiều tập: {leaked_groups}")

    def split_summary(rows: list[dict[str, object]], split_key: str) -> dict[str, object]:
        total = max(len(rows), 1)
        out: dict[str, object] = {}
        for s in SPLITS:
            subset = [x for x in rows if x[split_key] == s]
            cls_set: set[int] = set()
            box_count = 0
            for x in subset:
                box_count += int(x["num_boxes"])
                if x["classes"]:
                    cls_set.update(int(c) for c in str(x["classes"]).split(";"))
            missing = sorted(set(range(num_classes)) - cls_set)
            out[s] = {
                "images": len(subset),
                "boxes": box_count,
                "ratio": len(subset) / total,
                "covered_classes": len(cls_set),
                "missing_classes": missing,
            }
        return out

    before = split_summary(manifest_rows, "old_split")
    kept_rows = [x for x in manifest_rows if x["keep"]]
    after = split_summary(kept_rows, "new_split")

    for s in SPLITS:
        if after[s]["missing_classes"]:
            raise RuntimeError(f"Tập {s} sau khi làm sạch bị thiếu lớp: {after[s]['missing_classes']}")

    # Mã SHA-256 của manifest (dùng để khóa phiên bản trên Colab)
    header = [
        "image_id", "image_rel", "label_rel", "image_sha256", "label_sha256",
        "source_group", "old_split", "new_split", "keep", "drop_reason",
        "num_boxes", "classes",
    ]
    buf = [",".join(header)]
    for row in manifest_rows:
        buf.append(",".join(str(row[k]) for k in header))
    manifest_bytes = ("\n".join(buf) + "\n").encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    stats = {
        "manifest_sha256": manifest_sha256,
        "total_images": len(manifest_rows),
        "kept_images": len(kept_rows),
        "dropped_images": len(manifest_rows) - len(kept_rows),
        "before": before,
        "after": after,
        "ratio_drift": {
            s: round(abs(after[s]["ratio"] - before[s]["ratio"]), 6) for s in SPLITS
        },
    }

    size_stats = compute_small_box_cutoff(kept_rows, by_id, manifest_sha256, image_size=640)
    return manifest_rows, group_map, stats, size_stats, manifest_sha256


def compute_small_box_cutoff(
    kept_rows: list[dict[str, object]],
    by_id: dict[str, SampleRecord],
    manifest_sha256: str,
    image_size: int = 640,
) -> dict[str, object]:
    """Tính phân vị diện tích 25% trên train sau co giãn letterbox 640×640 (mục 3.4)."""
    areas_by_split: dict[str, list[float]] = {s: [] for s in SPLITS}
    for row in kept_rows:
        s = str(row["new_split"])
        r = by_id[str(row["image_id"])]
        scale = min(image_size / r.width, image_size / r.height)
        for _cls, _cx, _cy, w, h in r.boxes:
            bw = w * r.width * scale
            bh = h * r.height * scale
            areas_by_split[s].append(bw * bh)

    train_areas = sorted(areas_by_split["train"])
    rank = max(1, math.ceil(0.25 * len(train_areas)))
    cutoff = float(train_areas[rank - 1])

    splits_out: dict[str, object] = {}
    for s in SPLITS:
        arr = areas_by_split[s]
        small = sum(1 for a in arr if a <= cutoff)
        splits_out[s] = {
            "total_boxes": len(arr),
            "small_boxes": small,
            "small_ratio": small / len(arr) if arr else 0.0,
        }

    return {
        "manifest_sha256": manifest_sha256,
        "image_size": image_size,
        "rule": "ceil(0.25 * N) ascending on train resized boxes before augmentation",
        "small_cutoff": cutoff,
        "splits": splits_out,
    }


def export_cleaned_dataset(
    export_dir: Path,
    manifest_rows: list[dict[str, object]],
    by_id: dict[str, SampleRecord],
    names: list[str],
    use_symlink: bool = False,
) -> None:
    """Xuất bản sao YOLO sạch (không đụng tới dữ liệu gốc)."""
    for s in SPLITS:
        (export_dir / s / "images").mkdir(parents=True, exist_ok=True)
        (export_dir / s / "labels").mkdir(parents=True, exist_ok=True)

    for row in manifest_rows:
        if not row["keep"]:
            continue
        r = by_id[str(row["image_id"])]
        dst_split = str(row["new_split"])
        dst_img = export_dir / dst_split / "images" / r.image_path.name
        dst_lbl = export_dir / dst_split / "labels" / r.label_path.name

        if use_symlink:
            if not dst_img.exists():
                dst_img.symlink_to(r.image_path.resolve())
            if not dst_lbl.exists():
                dst_lbl.symlink_to(r.label_path.resolve())
        else:
            shutil.copy2(r.image_path, dst_img)
            shutil.copy2(r.label_path, dst_lbl)

    data_yaml = {
        "path": str(export_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (export_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Làm sạch bộ dữ liệu Ingredients.v1i.yolov11")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("Datasets/Ingredients.v1i.yolov11"),
        help="Thư mục gốc chứa data.yaml, train, valid, test",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=Path("Ket_qua/review.csv"),
        help="Tệp CSV chứa quyết định rà soát các cặp trùng/gần trùng",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục xuất manifest (mặc định: Ket_qua/data/<manifest_sha256>)",
    )
    parser.add_argument(
        "--scan-candidates",
        action="store_true",
        help="Quét thêm ứng viên trùng/gần trùng liên tập và lưu ra candidates.csv",
    )
    parser.add_argument(
        "--export-cleaned",
        type=Path,
        default=None,
        help="Nếu đặt, xuất bộ dữ liệu sạch (train/valid/test + data.yaml) sang thư mục này",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Dùng symlink thay vì copy khi dùng --export-cleaned",
    )
    args = parser.parse_args()

    print(f"[1/4] Kiểm tra toàn vẹn dữ liệu tại {args.dataset_dir} ...")
    records, names, errors = load_dataset(args.dataset_dir)
    print(f"      Đọc được {len(records)} ảnh, {len(names)} lớp.")
    if errors:
        print(f"      [CẢNH BÁO] Phát hiện {len(errors)} lỗi:")
        for e in errors[:20]:
            print(f"        - {e}")
        raise SystemExit("Dừng vì dữ liệu gốc có lỗi toàn vẹn cần xử lý.")

    by_id = {r.image_id: r for r in records}

    candidates: list[dict[str, object]] = []
    if args.scan_candidates:
        print("[2/4] Quét ứng viên rò rỉ dữ liệu liên tập (SHA-256, tên gốc, chuỗi thời gian, RGB 32×32) ...")
        candidates = scan_leakage_candidates(records)
        print(f"      Tìm thấy {len(candidates)} cặp ứng viên.")
    else:
        print("[2/4] Bỏ qua quét ứng viên (thêm --scan-candidates nếu muốn quét lại).")

    print(f"[3/4] Áp dụng quyết định rà soát từ {args.review_csv} ...")
    decisions = load_review_decisions(args.review_csv)
    manifest_rows, group_map, stats, size_stats, manifest_sha256 = build_manifest(
        records, decisions, len(names)
    )

    out_dir = args.output_dir or (Path("Ket_qua/data") / manifest_sha256)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ghi các tệp đầu ra
    header = [
        "image_id", "image_rel", "label_rel", "image_sha256", "label_sha256",
        "source_group", "old_split", "new_split", "keep", "drop_reason",
        "num_boxes", "classes",
    ]
    with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(manifest_rows)

    (out_dir / "groups.json").write_text(
        json.dumps(group_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "size_stats.json").write_text(
        json.dumps(size_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shutil.copy2(args.review_csv, out_dir / "review.csv")

    if candidates:
        cand_fields = ["image_id_1", "image_id_2", "methods", "orientation", "distance", "psnr"]
        with (out_dir / "candidates.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cand_fields)
            writer.writeheader()
            writer.writerows(candidates)

    if args.export_cleaned:
        print(f"      Xuất bộ dữ liệu sạch tới {args.export_cleaned} ...")
        export_cleaned_dataset(
            args.export_cleaned, manifest_rows, by_id, names, use_symlink=args.symlink
        )

    print(f"[4/4] Hoàn tất! Kết quả lưu tại: {out_dir}")
    print(f"      manifest_sha256 : {manifest_sha256}")
    print(f"      Tổng ảnh        : {stats['total_images']} | Giữ: {stats['kept_images']} | Loại: {stats['dropped_images']}")
    for s in SPLITS:
        b, a = stats["before"][s], stats["after"][s]
        print(
            f"      - {s:5s}: {b['images']:4d} -> {a['images']:4d} ảnh | "
            f"{b['boxes']:4d} -> {a['boxes']:4d} hộp | "
            f"{a['covered_classes']}/{len(names)} lớp"
        )
    print(f"      Ngưỡng hộp nhỏ  : {size_stats['small_cutoff']:.1f} px² (ở 640×640)")


if __name__ == "__main__":
    main()
