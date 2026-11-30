from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_parking_binary_dataset import (
    DEFAULT_PAIRS,
    build_gt_keys,
    pack_xyz_keys,
    parse_ply_header,
    record_features,
    record_xyz,
    split_names,
)


def block_keys_for_xyz(xyz: np.ndarray, block_size: float) -> np.ndarray:
    return np.floor(xyz[:, :2].astype(np.float64) / block_size).astype(np.int64)


def reservoir_update(
    slot: dict[str, Any],
    xyz: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    priorities: np.ndarray,
    capacity: int,
) -> None:
    if xyz.shape[0] == 0:
        return
    if "xyz" in slot:
        xyz = np.concatenate([slot["xyz"], xyz], axis=0)
        features = np.concatenate([slot["features"], features], axis=0)
        labels = np.concatenate([slot["labels"], labels], axis=0)
        priorities = np.concatenate([slot["priorities"], priorities], axis=0)
    else:
        xyz = xyz.copy()
        features = features.copy()
        labels = labels.copy()
        priorities = priorities.copy()

    if xyz.shape[0] > capacity:
        keep = np.argpartition(priorities, capacity - 1)[:capacity]
        xyz = xyz[keep]
        features = features[keep]
        labels = labels[keep]
        priorities = priorities[keep]

    slot["xyz"] = xyz.astype(np.float32, copy=False)
    slot["features"] = features.astype(np.float32, copy=False)
    slot["labels"] = labels.astype(np.int64, copy=False)
    slot["priorities"] = priorities


def update_blocks(
    blocks: dict[tuple[int, int], dict[str, Any]],
    xyz: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    block_size: float,
    capacity: int,
    rng: np.random.Generator,
) -> None:
    block_keys = block_keys_for_xyz(xyz, block_size)
    unique_keys, inverse = np.unique(block_keys, axis=0, return_inverse=True)
    for key_index, key in enumerate(unique_keys):
        indices = np.flatnonzero(inverse == key_index)
        key_tuple = (int(key[0]), int(key[1]))
        block = blocks.setdefault(key_tuple, {"seen_total": 0, "seen_positive": 0, "seen_background": 0})
        block_labels = labels[indices]
        positive = int(block_labels.sum())
        block["seen_total"] += int(indices.shape[0])
        block["seen_positive"] += positive
        block["seen_background"] += int(indices.shape[0] - positive)
        reservoir_update(
            block.setdefault("reservoir", {}),
            xyz[indices],
            features[indices],
            block_labels,
            rng.random(indices.shape[0]),
            capacity,
        )


def stream_original_blocks(
    path: Path,
    gt_keys: np.ndarray,
    voxel: float,
    block_size: float,
    sample_points: int,
    samples_per_block: int,
    reservoir_multiplier: int,
    chunk_size: int,
    rng: np.random.Generator,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    header = parse_ply_header(path)
    capacity = sample_points * samples_per_block * reservoir_multiplier
    blocks: dict[tuple[int, int], dict[str, Any]] = {}
    processed = 0
    positive = 0
    background = 0

    with path.open("rb") as file:
        file.seek(header.data_offset)
        while processed < header.vertex_count:
            count = min(chunk_size, header.vertex_count - processed)
            records = np.fromfile(file, dtype=header.dtype, count=count)
            if records.size == 0:
                break

            xyz = record_xyz(records)
            labels = np.isin(pack_xyz_keys(xyz, voxel), gt_keys, assume_unique=False).astype(np.int64)
            features = record_features(records)
            positive += int(labels.sum())
            background += int(labels.shape[0] - labels.sum())
            update_blocks(blocks, xyz, features, labels, block_size, capacity, rng)

            processed += int(records.size)
            if processed % (chunk_size * 10) == 0 or processed == header.vertex_count:
                print(
                    f"  all pass: {processed:,}/{header.vertex_count:,} points, "
                    f"parking {positive:,}, background {background:,}, blocks {len(blocks):,}",
                    flush=True,
                )

    if processed != header.vertex_count:
        raise ValueError(f"Read {processed} original points, expected {header.vertex_count}: {path}")
    return blocks, {
        "path": str(path),
        "points": int(header.vertex_count),
        "record_bytes": int(header.dtype.itemsize),
        "matched_parking_points": int(positive),
        "background_points": int(background),
        "matched_parking_percent": float(positive / max(header.vertex_count, 1) * 100.0),
        "blocks_seen": int(len(blocks)),
    }


def sample_reservoir(slot: dict[str, Any], count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = slot["xyz"]
    features = slot["features"]
    labels = slot["labels"]
    replace = xyz.shape[0] < count
    chosen = rng.choice(xyz.shape[0], size=count, replace=replace)
    return xyz[chosen], features[chosen], labels[chosen]


def write_block_samples(
    blocks: dict[tuple[int, int], dict[str, Any]],
    out_dir: Path,
    scene_name: str,
    scene_index: int,
    sample_points: int,
    samples_per_block: int,
    min_points_per_block: int,
    min_positive: int,
    val_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    eligible: list[tuple[tuple[int, int], dict[str, Any]]] = []
    skipped_low_total = 0
    skipped_low_positive = 0
    for key, block in blocks.items():
        if int(block["seen_total"]) < min_points_per_block:
            skipped_low_total += 1
            continue
        if int(block["seen_positive"]) < min_positive:
            skipped_low_positive += 1
            continue
        eligible.append((key, block))

    splits = split_names(len(eligible), val_fraction, test_fraction, rng)
    split_counts = {"train": 0, "val": 0, "test": 0}
    label_counts = {"parking_area": 0, "background": 0}
    natural_label_counts = {"parking_area": 0, "background": 0}

    for split in split_counts:
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    for block_id, ((key, block), split) in enumerate(zip(eligible, splits)):
        natural_label_counts["parking_area"] += int(block["seen_positive"])
        natural_label_counts["background"] += int(block["seen_background"])
        for sample_id in range(samples_per_block):
            xyz, features, labels = sample_reservoir(block["reservoir"], sample_points, rng)
            order = rng.permutation(sample_points)
            xyz = xyz[order]
            features = features[order]
            labels = labels[order]
            out_name = f"{scene_name}_c{scene_index:02d}_b{block_id:05d}_s{sample_id:02d}.npz"
            np.savez(
                out_dir / split / out_name,
                points=xyz.astype(np.float32, copy=False),
                features=features.astype(np.float32, copy=False),
                labels=labels.astype(np.int64, copy=False),
                feature_names=np.asarray(["red", "green", "blue", "nx", "ny", "nz"]),
                source=np.asarray(scene_name),
                block_id=np.asarray(int(key[0] * 1_000_000 + key[1]), dtype=np.int64),
            )
            split_counts[split] += 1
            positives = int(labels.sum())
            label_counts["parking_area"] += positives
            label_counts["background"] += int(labels.shape[0] - positives)

    sampled_total = label_counts["parking_area"] + label_counts["background"]
    natural_total = natural_label_counts["parking_area"] + natural_label_counts["background"]
    return {
        "eligible_blocks": int(len(eligible)),
        "skipped_low_total": int(skipped_low_total),
        "skipped_low_positive": int(skipped_low_positive),
        "split_counts": split_counts,
        "sample_label_counts": label_counts,
        "sample_parking_percent": float(label_counts["parking_area"] / max(sampled_total, 1) * 100.0),
        "eligible_natural_label_counts": natural_label_counts,
        "eligible_natural_parking_percent": float(
            natural_label_counts["parking_area"] / max(natural_total, 1) * 100.0
        ),
    }


def resolve_pairs(all_dir: Path, gt_dir: Path, scenes: set[str] | None = None) -> list[tuple[str, Path, Path]]:
    pairs: list[tuple[str, Path, Path]] = []
    for scene, gt_name in DEFAULT_PAIRS:
        if scenes is not None and scene not in scenes:
            continue
        all_path = all_dir / f"{scene}.ply"
        gt_path = gt_dir / gt_name
        if all_path.exists() and gt_path.exists():
            pairs.append((scene, all_path, gt_path))
    if not pairs:
        raise FileNotFoundError(f"No parking pairs found under {all_dir} and {gt_dir}")
    return pairs


def write_dataset_metadata(out_dir: Path, summary: dict[str, Any]) -> None:
    label_map = {
        "label_to_id": {"background": 0, "parking_area": 1},
        "id_to_label": {"0": "background", "1": "parking_area"},
        "class_names": {"0": "background", "1": "parking_area"},
    }
    (out_dir / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare natural-ratio parking segmentation blocks from all/gt PLY folders.")
    parser.add_argument("--all-dir", type=Path, default=Path("data/raw/all"))
    parser.add_argument("--gt-dir", type=Path, default=Path("data/raw/gt"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/parking_area_binary_vox10_natural_allblocks"),
    )
    parser.add_argument("--match-voxel", type=float, default=0.10)
    parser.add_argument("--block-size", type=float, default=10.0)
    parser.add_argument("--sample-points", type=int, default=4096)
    parser.add_argument("--samples-per-block", type=int, default=2)
    parser.add_argument("--reservoir-multiplier", type=int, default=4)
    parser.add_argument("--min-points-per-block", type=int, default=512)
    parser.add_argument("--min-positive", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--gt-chunk-size", type=int, default=2_000_000)
    parser.add_argument("--all-chunk-size", type=int, default=2_000_000)
    parser.add_argument("--merge-key-threshold", type=int, default=8_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    scenes_filter = set(args.scenes) if args.scenes else None
    pairs = resolve_pairs(args.all_dir.resolve(), args.gt_dir.resolve(), scenes_filter)

    total_split_counts = {"train": 0, "val": 0, "test": 0}
    total_sample_counts = {"parking_area": 0, "background": 0}
    scenes: list[dict[str, Any]] = []
    for scene_index, (scene, all_path, gt_path) in enumerate(pairs):
        print(f"\nscene {scene_index + 1}/{len(pairs)}: {scene}", flush=True)
        print(f"  all: {all_path}", flush=True)
        print(f"  gt : {gt_path}", flush=True)
        gt_keys, gt_summary = build_gt_keys(gt_path, args.match_voxel, args.gt_chunk_size, args.merge_key_threshold)
        blocks, all_summary = stream_original_blocks(
            all_path,
            gt_keys,
            args.match_voxel,
            args.block_size,
            args.sample_points,
            args.samples_per_block,
            args.reservoir_multiplier,
            args.all_chunk_size,
            rng,
        )
        write_summary = write_block_samples(
            blocks,
            out_dir,
            scene,
            scene_index,
            args.sample_points,
            args.samples_per_block,
            args.min_points_per_block,
            args.min_positive,
            args.val_fraction,
            args.test_fraction,
            rng,
        )
        for split, count in write_summary["split_counts"].items():
            total_split_counts[split] += int(count)
        for label, count in write_summary["sample_label_counts"].items():
            total_sample_counts[label] += int(count)
        scenes.append({"scene": scene, "all": all_summary, "gt": gt_summary, "samples": write_summary})
        scene_summary_dir = out_dir / "scene_summaries"
        scene_summary_dir.mkdir(parents=True, exist_ok=True)
        (scene_summary_dir / f"{scene}.json").write_text(json.dumps(scenes[-1], indent=2), encoding="utf-8")
        print(json.dumps(scenes[-1], indent=2), flush=True)

    total_points = total_sample_counts["parking_area"] + total_sample_counts["background"]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "parking_area_binary_vox10_natural",
        "description": (
            "Binary parking-area segmentation dataset with natural per-block label ratios. "
            "Unlike parking_area_binary_vox10_balanced, samples are not forced to 50/50."
        ),
        "settings": {
            "match_voxel": float(args.match_voxel),
            "block_size": float(args.block_size),
            "sample_points": int(args.sample_points),
            "samples_per_block": int(args.samples_per_block),
            "reservoir_multiplier": int(args.reservoir_multiplier),
            "min_points_per_block": int(args.min_points_per_block),
            "min_positive": int(args.min_positive),
            "val_fraction": float(args.val_fraction),
            "test_fraction": float(args.test_fraction),
            "seed": int(args.seed),
        },
        "feature_names": ["red", "green", "blue", "nx", "ny", "nz"],
        "split_counts": total_split_counts,
        "sample_label_counts": total_sample_counts,
        "sample_parking_percent": float(total_sample_counts["parking_area"] / max(total_points, 1) * 100.0),
        "scenes": scenes,
    }
    write_dataset_metadata(out_dir, summary)
    print("\nprepared natural dataset", flush=True)
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "split_counts": total_split_counts,
                "sample_parking_percent": summary["sample_parking_percent"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
