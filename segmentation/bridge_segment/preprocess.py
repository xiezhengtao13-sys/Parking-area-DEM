from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .config import ensure_dir, load_config, project_path
from .pc_io import PointCloud, annotation_class_name, read_cloud


def _label_key(value: Any) -> str:
    value = np.asarray(value).item()
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    numeric = float(value)
    rounded = round(numeric)
    if abs(numeric - rounded) < 1e-5:
        return str(int(rounded))
    return f"{numeric:.8g}"


def encode_labels(raw_labels: np.ndarray, label_to_id: dict[str, int]) -> np.ndarray:
    raw = np.asarray(raw_labels)
    if raw.dtype.kind == "f" and np.all(np.isfinite(raw)):
        rounded = np.rint(raw)
        if np.allclose(raw, rounded, atol=1e-5):
            raw = rounded.astype(np.int64)
    unique, inverse = np.unique(raw, return_inverse=True)
    encoded_unique = np.empty(unique.shape[0], dtype=np.int64)
    for index, value in enumerate(unique):
        key = _label_key(value)
        if key not in label_to_id:
            label_to_id[key] = len(label_to_id)
        encoded_unique[index] = label_to_id[key]
    return encoded_unique[inverse]


def discover_annotation_sources(dataset_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    annotation_roots = dataset_cfg.get("annotation_roots", [])
    annotation_dir_name = str(dataset_cfg.get("annotation_dir_name", "Annotations"))
    include_loose = bool(dataset_cfg.get("include_loose_annotation_files", False))
    sources: list[dict[str, Any]] = []
    loose_files: list[str] = []

    for root_value in annotation_roots:
        root = project_path(root_value)
        if not root.exists():
            raise FileNotFoundError(f"Annotation root does not exist: {root}")
        for annotation_dir in sorted(root.rglob(annotation_dir_name)):
            if annotation_dir.is_dir():
                sources.append({"type": "annotation_dir", "path": str(annotation_dir)})
        loose_paths = sorted(root.glob("*.txt"))
        if include_loose:
            sources.extend({"type": "annotation_file", "path": str(path)} for path in loose_paths)
        else:
            loose_files.extend(str(path) for path in loose_paths)

    if loose_files:
        print(
            "Ignoring loose txt files outside Annotations folders:\n"
            + "\n".join(f"  {path}" for path in loose_files[:10])
        )
        if len(loose_files) > 10:
            print(f"  ... {len(loose_files) - 10} more")
    return sources


def voxel_downsample(
    cloud: PointCloud,
    labels: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    if voxel_size <= 0:
        return cloud.xyz, cloud.features, labels
    origin = cloud.xyz.min(axis=0, keepdims=True)
    voxels = np.floor((cloud.xyz - origin) / voxel_size).astype(np.int64)
    _unique, keep = np.unique(voxels, axis=0, return_index=True)
    keep.sort()
    features = cloud.features[keep] if cloud.features is not None else None
    return cloud.xyz[keep], features, labels[keep]


def iter_blocks(
    xyz: np.ndarray,
    block_size: float,
    stride: float,
    min_points: int,
) -> list[np.ndarray]:
    xy = xyz[:, :2]
    xy_min = xy.min(axis=0)
    blocks: list[np.ndarray] = []

    if np.isclose(block_size, stride):
        cells = np.floor((xy - xy_min) / block_size).astype(np.int64)
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        changes = np.flatnonzero(np.any(np.diff(sorted_cells, axis=0) != 0, axis=1)) + 1
        starts = np.r_[0, changes]
        ends = np.r_[changes, order.shape[0]]
        for start, end in zip(starts, ends):
            if end - start >= min_points:
                blocks.append(order[start:end])
        return blocks

    xy_max = xy.max(axis=0)
    x_starts = np.arange(xy_min[0], xy_max[0] + 1e-6, stride)
    y_starts = np.arange(xy_min[1], xy_max[1] + 1e-6, stride)
    for x0 in x_starts:
        x1 = x0 + block_size
        x_mask = (xy[:, 0] >= x0) & (xy[:, 0] < x1)
        if not x_mask.any():
            continue
        for y0 in y_starts:
            y1 = y0 + block_size
            mask = x_mask & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
            if int(mask.sum()) >= min_points:
                blocks.append(np.flatnonzero(mask))
    return blocks


def split_blocks(count: int, val_fraction: float, test_fraction: float, rng: np.random.Generator) -> list[str]:
    if count == 0:
        return []
    order = rng.permutation(count)
    split = np.full(count, "train", dtype=object)
    test_count = int(round(count * test_fraction))
    val_count = int(round(count * val_fraction))
    if count > 1 and val_fraction > 0:
        val_count = max(1, val_count)
    split[order[:test_count]] = "test"
    split[order[test_count : test_count + val_count]] = "val"
    return [str(value) for value in split]


def _write_npz(
    path: Path,
    xyz: np.ndarray,
    features: np.ndarray | None,
    labels: np.ndarray,
    feature_names: list[str],
    source: str,
    block_id: int,
) -> None:
    payload: dict[str, Any] = {
        "points": xyz.astype(np.float32),
        "labels": labels.astype(np.int64),
        "feature_names": np.asarray(feature_names),
        "source": np.asarray(source),
        "block_id": np.asarray(block_id, dtype=np.int64),
    }
    if features is not None:
        payload["features"] = features.astype(np.float32)
    np.savez(path, **payload)


def _read_txt_chunks(path: Path, chunk_rows: int):
    with path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
                chunk = np.loadtxt(f, dtype=np.float32, max_rows=chunk_rows)
            if chunk.size == 0:
                break
            if chunk.ndim == 1:
                chunk = chunk.reshape(1, -1)
            yield chunk


def _update_block_sample(
    block: dict[str, Any],
    xyz: np.ndarray,
    features: np.ndarray | None,
    labels: np.ndarray,
    priorities: np.ndarray,
    capacity: int,
) -> None:
    if "xyz" in block:
        xyz = np.concatenate([block["xyz"], xyz], axis=0)
        labels = np.concatenate([block["labels"], labels], axis=0)
        priorities = np.concatenate([block["priorities"], priorities], axis=0)
        if features is not None:
            features = np.concatenate([block["features"], features], axis=0)
    elif features is not None:
        features = features.copy()

    if xyz.shape[0] > capacity:
        keep = np.argpartition(priorities, capacity - 1)[:capacity]
        xyz = xyz[keep]
        labels = labels[keep]
        priorities = priorities[keep]
        if features is not None:
            features = features[keep]

    block["xyz"] = xyz.astype(np.float32, copy=False)
    block["labels"] = labels.astype(np.int64, copy=False)
    block["priorities"] = priorities
    if features is not None:
        block["features"] = features.astype(np.float32, copy=False)


def _annotation_files_for_source(source: dict[str, Any]) -> list[Path]:
    path = project_path(source["path"])
    source_type = str(source.get("type", "")).lower()
    if source_type in {"annotation_file", "annotation_txt"} or path.is_file():
        return [path]
    annotation_dir = path if path.name.lower() == "annotations" else path / "Annotations"
    return sorted(annotation_dir.glob("*.txt"))


def prepare_annotation_source(
    source: dict[str, Any],
    cloud_index: int,
    out_dir: Path,
    dataset_cfg: dict[str, Any],
    label_to_id: dict[str, int],
    rng: np.random.Generator,
    dry_run: bool,
) -> tuple[dict[str, int], dict[str, Any]]:
    block_size = float(dataset_cfg.get("block_size", 10.0))
    sample_points = int(dataset_cfg.get("sample_points", 4096))
    samples_per_block = int(dataset_cfg.get("samples_per_block", 1))
    min_points = int(dataset_cfg.get("min_points_per_block", 256))
    val_fraction = float(dataset_cfg.get("val_fraction", 0.2))
    test_fraction = float(dataset_cfg.get("test_fraction", 0.0))
    capacity = sample_points * samples_per_block
    chunk_rows = int(dataset_cfg.get("chunk_rows", 250000))
    feature_fields = list(source.get("feature_fields", dataset_cfg.get("feature_fields", ["rgb"])))
    if feature_fields != ["rgb"]:
        raise ValueError("Streaming annotation preprocessing currently supports feature_fields=['rgb'].")
    if float(dataset_cfg.get("voxel_size", 0.0)) > 0:
        raise ValueError("Streaming annotation preprocessing does not support voxel_size > 0.")

    files = _annotation_files_for_source(source)
    if not files:
        raise FileNotFoundError(f"No annotation txt files found for source: {source['path']}")

    blocks: dict[tuple[int, int], dict[str, Any]] = {}
    source_path = project_path(source["path"])
    total_points = 0
    file_summaries: list[dict[str, Any]] = []

    for file in files:
        class_name = annotation_class_name(file)
        if class_name not in label_to_id:
            label_to_id[class_name] = len(label_to_id)
        label_id = label_to_id[class_name]
        file_points = 0

        for chunk in _read_txt_chunks(file, chunk_rows):
            if chunk.shape[1] < 6:
                raise ValueError(f"Annotation file must have x y z r g b columns: {file}")
            xyz = chunk[:, :3].astype(np.float32, copy=False)
            rgb = (np.clip(chunk[:, 3:6], 0, 255) / 255.0).astype(np.float32, copy=False)
            labels = np.full(xyz.shape[0], label_id, dtype=np.int64)
            keys = np.floor(xyz[:, :2] / block_size).astype(np.int64)
            unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)

            for key_index, key in enumerate(unique_keys):
                point_indices = np.flatnonzero(inverse == key_index)
                key_tuple = (int(key[0]), int(key[1]))
                block = blocks.setdefault(key_tuple, {"seen": 0})
                priorities = rng.random(point_indices.shape[0])
                _update_block_sample(
                    block,
                    xyz[point_indices],
                    rgb[point_indices],
                    labels[point_indices],
                    priorities,
                    capacity,
                )
                block["seen"] += int(point_indices.shape[0])

            file_points += int(xyz.shape[0])
            total_points += int(xyz.shape[0])

        file_summaries.append({"file": str(file), "class": class_name, "points": file_points})
        print(f"  {file.name}: {file_points:,} points as {class_name}")

    eligible_blocks = [(key, block) for key, block in blocks.items() if int(block["seen"]) >= min_points]
    block_splits = split_blocks(len(eligible_blocks), val_fraction, test_fraction, rng)
    split_counts = {"train": 0, "val": 0, "test": 0}

    stem_source = source_path.parent if source_path.name.lower() == "annotations" else source_path
    stem = stem_source.stem.replace(" ", "_")

    if not dry_run:
        for block_id, ((key, block), split) in enumerate(zip(eligible_blocks, block_splits)):
            xyz = block["xyz"]
            features = block.get("features")
            labels = block["labels"]
            for sample_id in range(samples_per_block):
                replace = xyz.shape[0] < sample_points
                chosen = rng.choice(xyz.shape[0], size=sample_points, replace=replace)
                out_name = f"{stem}_c{cloud_index:02d}_b{block_id:05d}_s{sample_id:02d}.npz"
                _write_npz(
                    out_dir / split / out_name,
                    xyz[chosen],
                    features[chosen] if features is not None else None,
                    labels[chosen],
                    ["red", "green", "blue"],
                    str(source_path),
                    int(key[0] * 1000000 + key[1]),
                )
                split_counts[split] += 1

    summary = {
        "source": str(source_path),
        "points": total_points,
        "blocks": len(eligible_blocks),
        "feature_names": ["red", "green", "blue"],
        "files": file_summaries,
        "streamed": True,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=2))
    return split_counts, summary


def prepare_dataset(config: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    dataset_cfg = config["dataset"]
    out_dir = ensure_dir(dataset_cfg["processed_dir"])
    for split in ["train", "val", "test"]:
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(dataset_cfg.get("seed", 42)))
    feature_fields = list(dataset_cfg.get("feature_fields", []))
    stream_annotations = bool(dataset_cfg.get("stream_annotations", True))
    block_size = float(dataset_cfg.get("block_size", 10.0))
    stride = float(dataset_cfg.get("stride", block_size))
    sample_points = int(dataset_cfg.get("sample_points", 4096))
    samples_per_block = int(dataset_cfg.get("samples_per_block", 1))
    min_points = int(dataset_cfg.get("min_points_per_block", 256))
    val_fraction = float(dataset_cfg.get("val_fraction", 0.2))
    test_fraction = float(dataset_cfg.get("test_fraction", 0.0))
    voxel_size = float(dataset_cfg.get("voxel_size", 0.0))

    label_to_id: dict[str, int] = {
        str(label): index for index, label in enumerate(dataset_cfg.get("class_labels", []))
    }
    split_counts = {"train": 0, "val": 0, "test": 0}
    cloud_summaries: list[dict[str, Any]] = []

    raw_clouds = list(dataset_cfg.get("raw_clouds", []))
    raw_clouds.extend(discover_annotation_sources(dataset_cfg))
    if not raw_clouds:
        raise ValueError("No training sources found. Set dataset.raw_clouds or dataset.annotation_roots.")

    for cloud_index, source in enumerate(raw_clouds):
        source = dict(source)
        is_annotation_source = str(source.get("type", "")).lower() in {
            "annotation_dir",
            "annotation_file",
            "annotation_txt",
            "annotations",
            "s3dis",
        }
        if stream_annotations and is_annotation_source:
            source["feature_fields"] = feature_fields
            source_counts, summary = prepare_annotation_source(
                source=source,
                cloud_index=cloud_index,
                out_dir=out_dir,
                dataset_cfg=dataset_cfg,
                label_to_id=label_to_id,
                rng=rng,
                dry_run=dry_run,
            )
            cloud_summaries.append(summary)
            for split, count in source_counts.items():
                split_counts[split] += count
            continue

        if is_annotation_source:
            source["class_to_id"] = label_to_id
        cloud = read_cloud(source, default_feature_fields=feature_fields)
        if cloud.labels is None:
            raise ValueError(f"Training source has no labels. Add label_field/label_column for {cloud.source_path}")
        encoded = cloud.labels.astype(np.int64) if is_annotation_source else encode_labels(cloud.labels, label_to_id)
        xyz, features, labels = voxel_downsample(cloud, encoded, voxel_size)
        blocks = iter_blocks(xyz, block_size=block_size, stride=stride, min_points=min_points)
        block_splits = split_blocks(len(blocks), val_fraction, test_fraction, rng)

        summary = {
            "source": str(cloud.source_path),
            "points": int(cloud.xyz.shape[0]),
            "points_after_voxel": int(xyz.shape[0]),
            "blocks": len(blocks),
            "feature_names": cloud.feature_names,
        }
        cloud_summaries.append(summary)
        print(json.dumps(summary, indent=2))

        if dry_run:
            continue

        stem_source = cloud.source_path.parent if cloud.source_path.name.lower() == "annotations" else cloud.source_path
        stem = stem_source.stem.replace(" ", "_")
        for block_id, (indices, split) in enumerate(zip(blocks, block_splits)):
            for sample_id in range(samples_per_block):
                replace = indices.shape[0] < sample_points
                chosen = rng.choice(indices, size=sample_points, replace=replace)
                out_name = f"{stem}_c{cloud_index:02d}_b{block_id:05d}_s{sample_id:02d}.npz"
                _write_npz(
                    out_dir / split / out_name,
                    xyz[chosen],
                    features[chosen] if features is not None else None,
                    labels[chosen],
                    cloud.feature_names,
                    str(cloud.source_path),
                    block_id,
                )
                split_counts[split] += 1

    class_names = dataset_cfg.get("class_names", {})
    id_to_label = {str(idx): label for label, idx in sorted(label_to_id.items(), key=lambda item: item[1])}
    label_map = {
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "class_names": {str(idx): class_names.get(label, f"class_{label}") for idx, label in id_to_label.items()},
    }
    if not dry_run:
        with (out_dir / "label_map.json").open("w", encoding="utf-8") as f:
            json.dump(label_map, f, indent=2)
        with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": dataset_cfg.get("name", out_dir.name),
                    "split_counts": split_counts,
                    "clouds": cloud_summaries,
                    "sample_points": sample_points,
                    "block_size": block_size,
                    "stride": stride,
                    "features": feature_fields,
                },
                f,
                indent=2,
            )
    print(f"Prepared samples: {split_counts}")
    print(f"Label map: {label_map}")
    return {"split_counts": split_counts, "label_map": label_map, "clouds": cloud_summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare point cloud segmentation blocks.")
    parser.add_argument("--config", default="configs/girder_bridge_pointnet.json")
    parser.add_argument("--dry-run", action="store_true", help="Read and summarize data without writing samples.")
    args = parser.parse_args()
    config = load_config(args.config)
    prepare_dataset(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
