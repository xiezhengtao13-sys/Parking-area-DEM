from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


PLY_TYPES: dict[str, str] = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

# Scene identifiers are anonymised; the raw point clouds are not public (see README).
DEFAULT_PAIRS = [
    ("scene_1", "scene_1_gt.ply"),
    ("scene_2", "scene_2_gt.ply"),
    ("scene_3", "scene_3_gt.ply"),
    ("scene_4", "scene_4_gt.ply"),
    ("scene_5", "scene_5_gt.ply"),
    ("scene_6", "scene_6_gt.ply"),
]

PACK_ORIGIN = -10000.0
PACK_BITS = 21
PACK_MASK = (1 << PACK_BITS) - 1


@dataclass(frozen=True)
class PlyHeader:
    vertex_count: int
    dtype: np.dtype
    data_offset: int
    properties: list[tuple[str, str]]


def parse_ply_header(path: Path) -> PlyHeader:
    lines: list[str] = []
    elements: list[tuple[str, int]] = []
    properties: list[tuple[str, str]] = []
    current_element: str | None = None
    ply_format = ""

    with path.open("rb") as file:
        while True:
            raw = file.readline()
            if not raw:
                raise ValueError(f"PLY header ended before end_header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            parts = line.split()

            if len(parts) >= 3 and parts[0] == "format":
                ply_format = parts[1]
            elif len(parts) >= 3 and parts[0] == "element":
                current_element = parts[1]
                elements.append((parts[1], int(parts[2])))
            elif current_element == "vertex" and len(parts) >= 3 and parts[0] == "property":
                if parts[1] == "list":
                    raise ValueError(f"List vertex properties are not supported: {path}")
                properties.append((parts[2], parts[1]))
            elif line == "end_header":
                data_offset = file.tell()
                break

    if not lines or lines[0] != "ply":
        raise ValueError(f"Not a PLY file: {path}")
    if ply_format != "binary_little_endian":
        raise ValueError(f"Only binary_little_endian PLY is supported, got {ply_format!r}: {path}")
    if len(elements) != 1 or elements[0][0] != "vertex":
        raise ValueError(f"Expected vertex-only PLY, got elements {elements}: {path}")

    dtype_fields: list[tuple[str, str]] = []
    for name, kind in properties:
        if kind not in PLY_TYPES:
            raise ValueError(f"Unsupported PLY property {kind!r} for {name!r}: {path}")
        dtype_fields.append((name, PLY_TYPES[kind]))

    dtype = np.dtype(dtype_fields)
    for name in ("x", "y", "z"):
        if name not in (dtype.names or ()):
            raise ValueError(f"Missing coordinate field {name!r}: {path}")
    return PlyHeader(vertex_count=elements[0][1], dtype=dtype, data_offset=data_offset, properties=properties)


def record_xyz(records: np.ndarray) -> np.ndarray:
    return np.column_stack([records["x"], records["y"], records["z"]]).astype(np.float32, copy=False)


def record_features(records: np.ndarray) -> np.ndarray:
    names = records.dtype.names or ()
    chunks: list[np.ndarray] = []
    if all(name in names for name in ("red", "green", "blue")):
        rgb = np.column_stack([records["red"], records["green"], records["blue"]]).astype(np.float32) / 255.0
        chunks.append(rgb)
    if all(name in names for name in ("nx", "ny", "nz")):
        normals = np.column_stack([records["nx"], records["ny"], records["nz"]]).astype(np.float32)
        chunks.append(normals)
    if not chunks:
        return np.zeros((records.shape[0], 0), dtype=np.float32)
    return np.concatenate(chunks, axis=1).astype(np.float32, copy=False)


def pack_xyz_keys(xyz: np.ndarray, voxel: float) -> np.ndarray:
    q = np.rint((xyz.astype(np.float64) - PACK_ORIGIN) / voxel).astype(np.int64)
    if np.any(q < 0) or np.any(q > PACK_MASK):
        raise ValueError("Packed coordinate exceeded 21-bit range; adjust PACK_ORIGIN or voxel size.")
    x = q[:, 0].astype(np.uint64)
    y = q[:, 1].astype(np.uint64)
    z = q[:, 2].astype(np.uint64)
    return (x << np.uint64(42)) | (y << np.uint64(21)) | z


def build_gt_keys(path: Path, voxel: float, chunk_size: int, merge_threshold: int) -> tuple[np.ndarray, dict[str, Any]]:
    header = parse_ply_header(path)
    merged = np.empty(0, dtype=np.uint64)
    pending: list[np.ndarray] = []
    pending_count = 0
    processed = 0

    with path.open("rb") as file:
        file.seek(header.data_offset)
        while processed < header.vertex_count:
            count = min(chunk_size, header.vertex_count - processed)
            records = np.fromfile(file, dtype=header.dtype, count=count)
            if records.size == 0:
                break
            keys = np.unique(pack_xyz_keys(record_xyz(records), voxel))
            pending.append(keys)
            pending_count += int(keys.shape[0])
            processed += int(records.size)

            if pending_count >= merge_threshold:
                merged = np.unique(np.concatenate([merged, *pending]))
                pending = []
                pending_count = 0
            if processed % (chunk_size * 10) == 0 or processed == header.vertex_count:
                print(f"  gt keys: {processed:,}/{header.vertex_count:,} points, unique {merged.shape[0] + pending_count:,}", flush=True)

    if processed != header.vertex_count:
        raise ValueError(f"Read {processed} GT points, expected {header.vertex_count}: {path}")
    if pending:
        merged = np.unique(np.concatenate([merged, *pending]))
    return merged, {
        "path": str(path),
        "points": int(header.vertex_count),
        "record_bytes": int(header.dtype.itemsize),
        "unique_voxels": int(merged.shape[0]),
    }


def block_keys_for_xyz(xyz: np.ndarray, block_size: float) -> np.ndarray:
    return np.floor(xyz[:, :2].astype(np.float64) / block_size).astype(np.int64)


def _reservoir_update(slot: dict[str, Any], xyz: np.ndarray, features: np.ndarray, priorities: np.ndarray, capacity: int) -> None:
    if xyz.shape[0] == 0:
        return
    if "xyz" in slot:
        xyz = np.concatenate([slot["xyz"], xyz], axis=0)
        features = np.concatenate([slot["features"], features], axis=0)
        priorities = np.concatenate([slot["priorities"], priorities], axis=0)
    else:
        xyz = xyz.copy()
        features = features.copy()
        priorities = priorities.copy()

    if xyz.shape[0] > capacity:
        keep = np.argpartition(priorities, capacity - 1)[:capacity]
        xyz = xyz[keep]
        features = features[keep]
        priorities = priorities[keep]

    slot["xyz"] = xyz.astype(np.float32, copy=False)
    slot["features"] = features.astype(np.float32, copy=False)
    slot["priorities"] = priorities


def update_blocks(
    blocks: dict[tuple[int, int], dict[str, Any]],
    xyz: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    block_size: float,
    capacity_per_class: int,
    rng: np.random.Generator,
) -> None:
    block_keys = block_keys_for_xyz(xyz, block_size)
    unique_keys, inverse = np.unique(block_keys, axis=0, return_inverse=True)
    for key_index, key in enumerate(unique_keys):
        indices = np.flatnonzero(inverse == key_index)
        key_tuple = (int(key[0]), int(key[1]))
        block = blocks.setdefault(key_tuple, {"seen_positive": 0, "seen_background": 0})
        block_labels = labels[indices]

        positive_indices = indices[block_labels == 1]
        background_indices = indices[block_labels == 0]
        block["seen_positive"] += int(positive_indices.shape[0])
        block["seen_background"] += int(background_indices.shape[0])

        if positive_indices.shape[0]:
            _reservoir_update(
                block.setdefault("positive", {}),
                xyz[positive_indices],
                features[positive_indices],
                rng.random(positive_indices.shape[0]),
                capacity_per_class,
            )
        if background_indices.shape[0]:
            _reservoir_update(
                block.setdefault("background", {}),
                xyz[background_indices],
                features[background_indices],
                rng.random(background_indices.shape[0]),
                capacity_per_class,
            )


def stream_original_blocks(
    path: Path,
    gt_keys: np.ndarray,
    voxel: float,
    block_size: float,
    sample_points: int,
    samples_per_block: int,
    chunk_size: int,
    rng: np.random.Generator,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    header = parse_ply_header(path)
    capacity = sample_points * samples_per_block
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
            keys = pack_xyz_keys(xyz, voxel)
            labels = np.isin(keys, gt_keys, assume_unique=False).astype(np.int64)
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


def split_names(count: int, val_fraction: float, test_fraction: float, rng: np.random.Generator) -> list[str]:
    order = rng.permutation(count)
    split = np.full(count, "train", dtype=object)
    test_count = int(round(count * test_fraction))
    val_count = int(round(count * val_fraction))
    if count > 1 and test_fraction > 0:
        test_count = max(1, test_count)
    if count > 1 and val_fraction > 0:
        val_count = max(1, val_count)
    split[order[:test_count]] = "test"
    split[order[test_count : test_count + val_count]] = "val"
    return [str(value) for value in split]


def sample_class(slot: dict[str, Any], count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    xyz = slot["xyz"]
    features = slot["features"]
    replace = xyz.shape[0] < count
    chosen = rng.choice(xyz.shape[0], size=count, replace=replace)
    return xyz[chosen], features[chosen]


def write_block_samples(
    blocks: dict[tuple[int, int], dict[str, Any]],
    out_dir: Path,
    scene_name: str,
    scene_index: int,
    sample_points: int,
    samples_per_block: int,
    min_points_per_block: int,
    min_positive: int,
    min_background: int,
    val_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    eligible: list[tuple[tuple[int, int], dict[str, Any]]] = []
    skipped_single_class = 0
    for key, block in blocks.items():
        total_seen = int(block["seen_positive"]) + int(block["seen_background"])
        if total_seen < min_points_per_block:
            continue
        if int(block["seen_positive"]) < min_positive or int(block["seen_background"]) < min_background:
            skipped_single_class += 1
            continue
        eligible.append((key, block))

    splits = split_names(len(eligible), val_fraction, test_fraction, rng)
    split_counts = {"train": 0, "val": 0, "test": 0}
    label_counts = {"parking_area": 0, "background": 0}

    for split in split_counts:
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    for block_id, ((key, block), split) in enumerate(zip(eligible, splits)):
        for sample_id in range(samples_per_block):
            positive_count = sample_points // 2
            background_count = sample_points - positive_count
            pos_xyz, pos_features = sample_class(block["positive"], positive_count, rng)
            bg_xyz, bg_features = sample_class(block["background"], background_count, rng)

            xyz = np.concatenate([bg_xyz, pos_xyz], axis=0).astype(np.float32, copy=False)
            features = np.concatenate([bg_features, pos_features], axis=0).astype(np.float32, copy=False)
            labels = np.concatenate(
                [
                    np.zeros(background_count, dtype=np.int64),
                    np.ones(positive_count, dtype=np.int64),
                ]
            )
            order = rng.permutation(sample_points)
            xyz = xyz[order]
            features = features[order]
            labels = labels[order]

            out_name = f"{scene_name}_c{scene_index:02d}_b{block_id:05d}_s{sample_id:02d}.npz"
            np.savez(
                out_dir / split / out_name,
                points=xyz,
                features=features,
                labels=labels,
                feature_names=np.asarray(["red", "green", "blue", "nx", "ny", "nz"]),
                source=np.asarray(scene_name),
                block_id=np.asarray(int(key[0] * 1_000_000 + key[1]), dtype=np.int64),
            )
            split_counts[split] += 1
            label_counts["parking_area"] += int(positive_count)
            label_counts["background"] += int(background_count)

    return {
        "eligible_blocks": int(len(eligible)),
        "skipped_single_class_or_low_class_count": int(skipped_single_class),
        "split_counts": split_counts,
        "sample_label_counts": label_counts,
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
        raise FileNotFoundError(f"No default parking pairs found under {all_dir} and {gt_dir}")
    return pairs


def write_dataset_metadata(out_dir: Path, summary: dict[str, Any]) -> None:
    label_map = {
        "label_to_id": {"background": 0, "parking_area": 1},
        "id_to_label": {"0": "background", "1": "parking_area"},
        "class_names": {"0": "background", "1": "parking_area"},
    }
    with (out_dir / "label_map.json").open("w", encoding="utf-8") as file:
        json.dump(label_map, file, indent=2)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare binary parking-area segmentation samples from all/gt PLY folders.")
    parser.add_argument("--all-dir", type=Path, default=Path("data/raw/all"))
    parser.add_argument("--gt-dir", type=Path, default=Path("data/raw/gt"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/parking_area_binary"))
    parser.add_argument("--match-voxel", type=float, default=0.10)
    parser.add_argument("--block-size", type=float, default=10.0)
    parser.add_argument("--sample-points", type=int, default=4096)
    parser.add_argument("--samples-per-block", type=int, default=2)
    parser.add_argument("--min-points-per-block", type=int, default=512)
    parser.add_argument("--min-positive", type=int, default=64)
    parser.add_argument("--min-background", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--gt-chunk-size", type=int, default=2_000_000)
    parser.add_argument("--all-chunk-size", type=int, default=2_000_000)
    parser.add_argument("--merge-key-threshold", type=int, default=8_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes", nargs="*", default=None, help="Optional scene names to process.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    scenes_filter = set(args.scenes) if args.scenes else None
    pairs = resolve_pairs(args.all_dir.resolve(), args.gt_dir.resolve(), scenes_filter)

    total_split_counts = {"train": 0, "val": 0, "test": 0}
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
            args.min_background,
            args.val_fraction,
            args.test_fraction,
            rng,
        )
        for split, count in write_summary["split_counts"].items():
            total_split_counts[split] += int(count)
        scenes.append({"scene": scene, "all": all_summary, "gt": gt_summary, "samples": write_summary})
        scene_summary_dir = out_dir / "scene_summaries"
        scene_summary_dir.mkdir(parents=True, exist_ok=True)
        with (scene_summary_dir / f"{scene}.json").open("w", encoding="utf-8") as file:
            json.dump(scenes[-1], file, indent=2)
        print(json.dumps(scenes[-1], indent=2), flush=True)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "parking_area_binary",
        "description": "Binary parking-area segmentation dataset. label 1 = gt parking-area points matched into all cloud; label 0 = background.",
        "settings": {
            "match_voxel": float(args.match_voxel),
            "block_size": float(args.block_size),
            "sample_points": int(args.sample_points),
            "samples_per_block": int(args.samples_per_block),
            "min_points_per_block": int(args.min_points_per_block),
            "min_positive": int(args.min_positive),
            "min_background": int(args.min_background),
            "val_fraction": float(args.val_fraction),
            "test_fraction": float(args.test_fraction),
            "seed": int(args.seed),
        },
        "feature_names": ["red", "green", "blue", "nx", "ny", "nz"],
        "split_counts": total_split_counts,
        "scenes": scenes,
    }
    write_dataset_metadata(out_dir, summary)
    print("\nprepared dataset", flush=True)
    print(json.dumps({"out_dir": str(out_dir), "split_counts": total_split_counts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
