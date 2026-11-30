from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bridge_segment.config import load_config, project_path
from bridge_segment.model import build_model
from scripts.prepare_parking_binary_dataset import parse_ply_header, record_features, record_xyz

CELL_OFFSET = np.uint64(1 << 31)


def pack_cell_keys(xyz: np.ndarray, block_size: float) -> np.ndarray:
    cells = np.floor(xyz[:, :2].astype(np.float64) / block_size).astype(np.int64)
    shifted = cells + int(CELL_OFFSET)
    if np.any(shifted < 0) or np.any(shifted > np.iinfo(np.uint32).max):
        raise ValueError("Cell coordinate exceeded signed 32-bit packing range.")
    x = shifted[:, 0].astype(np.uint64)
    y = shifted[:, 1].astype(np.uint64)
    return (x << np.uint64(32)) | y


def load_model(config_path: Path, checkpoint_path: Path) -> tuple[dict[str, Any], torch.nn.Module, torch.device]:
    config = load_config(config_path)
    try:
        checkpoint = torch.load(project_path(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(project_path(checkpoint_path), map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = dict(checkpoint.get("model_config", config.get("model", {})))
    model_cfg["dropout"] = 0.0
    model = build_model(model_cfg, int(checkpoint["input_channels"]), int(checkpoint["num_classes"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return config, model, device


def stage_scene(
    source: Path,
    cache_dir: Path,
    block_size: float,
    chunk_size: int,
) -> dict[str, Any]:
    header = parse_ply_header(source)
    cache_dir.mkdir(parents=True, exist_ok=True)
    xyz_map = np.memmap(cache_dir / "xyz.float32", mode="w+", dtype=np.float32, shape=(header.vertex_count, 3))
    feature_map = np.memmap(cache_dir / "features.float32", mode="w+", dtype=np.float32, shape=(header.vertex_count, 6))
    cell_map = np.memmap(cache_dir / "cell_keys.uint64", mode="w+", dtype=np.uint64, shape=(header.vertex_count,))

    processed = 0
    xy_min = np.array([np.inf, np.inf], dtype=np.float64)
    xy_max = np.array([-np.inf, -np.inf], dtype=np.float64)
    z_min = float("inf")
    z_max = float("-inf")
    start_time = time.time()

    with source.open("rb") as file:
        file.seek(header.data_offset)
        while processed < header.vertex_count:
            count = min(chunk_size, header.vertex_count - processed)
            records = np.fromfile(file, dtype=header.dtype, count=count)
            if records.size == 0:
                break

            xyz = record_xyz(records)
            features = record_features(records)
            if features.shape[1] != 6:
                raise ValueError(f"Expected 6 features (rgb,nx,ny,nz), got {features.shape[1]}.")

            stop = processed + records.size
            xyz_map[processed:stop] = xyz
            feature_map[processed:stop] = features
            cell_map[processed:stop] = pack_cell_keys(xyz, block_size)
            xy_min = np.minimum(xy_min, xyz[:, :2].min(axis=0))
            xy_max = np.maximum(xy_max, xyz[:, :2].max(axis=0))
            z_min = min(z_min, float(xyz[:, 2].min()))
            z_max = max(z_max, float(xyz[:, 2].max()))

            processed = stop
            if processed % (chunk_size * 10) == 0 or processed == header.vertex_count:
                elapsed = max(time.time() - start_time, 1e-6)
                rate = processed / elapsed
                print(f"stage: {processed:,}/{header.vertex_count:,} points ({rate:,.0f} pts/s)", flush=True)

    if processed != header.vertex_count:
        raise ValueError(f"Read {processed} points, expected {header.vertex_count}: {source}")

    xyz_map.flush()
    feature_map.flush()
    cell_map.flush()
    unique_cells = int(np.unique(cell_map).shape[0])
    return {
        "points": int(header.vertex_count),
        "record_bytes": int(header.dtype.itemsize),
        "xy_min": [float(v) for v in xy_min],
        "xy_max": [float(v) for v in xy_max],
        "z_min": float(z_min),
        "z_max": float(z_max),
        "unique_cells": unique_cells,
    }


def normalize_input(xyz: np.ndarray, features: np.ndarray) -> np.ndarray:
    local = xyz.astype(np.float32).copy()
    local -= local.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(local, axis=1).max()
    if scale > 0:
        local /= scale
    return np.concatenate([local, features.astype(np.float32)], axis=1)


def predict_scene(
    cache_dir: Path,
    point_count: int,
    model: torch.nn.Module,
    device: torch.device,
    sample_points: int,
    batch_size: int,
) -> dict[str, Any]:
    xyz_map = np.memmap(cache_dir / "xyz.float32", mode="r", dtype=np.float32, shape=(point_count, 3))
    feature_map = np.memmap(cache_dir / "features.float32", mode="r", dtype=np.float32, shape=(point_count, 6))
    cell_map = np.memmap(cache_dir / "cell_keys.uint64", mode="r", dtype=np.uint64, shape=(point_count,))
    pred_map = np.memmap(cache_dir / "pred.uint8", mode="w+", dtype=np.uint8, shape=(point_count,))

    print("sorting cell keys", flush=True)
    sort_start = time.time()
    order = np.argsort(cell_map, kind="stable")
    sorted_keys = cell_map[order]
    changes = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1 if point_count > 1 else np.empty(0, dtype=np.int64)
    starts = np.r_[0, changes]
    ends = np.r_[changes, point_count]
    print(f"sorted {point_count:,} points into {starts.shape[0]:,} cells in {time.time() - sort_start:.1f}s", flush=True)

    batch_inputs: list[np.ndarray] = []
    batch_targets: list[np.ndarray] = []
    predicted = 0
    start_time = time.time()

    def flush() -> None:
        nonlocal batch_inputs, batch_targets, predicted
        if not batch_inputs:
            return
        tensor = torch.from_numpy(np.stack(batch_inputs, axis=0)).to(device)
        with torch.no_grad():
            batch_pred = model(tensor).argmax(dim=1).detach().cpu().numpy().astype(np.uint8)
        for row, target in enumerate(batch_targets):
            pred_map[target] = batch_pred[row, : target.shape[0]]
            predicted += int(target.shape[0])
        if predicted % (sample_points * batch_size * 50) < sample_points * batch_size:
            elapsed = max(time.time() - start_time, 1e-6)
            print(f"predict: {predicted:,}/{point_count:,} points ({predicted / elapsed:,.0f} pts/s)", flush=True)
        batch_inputs = []
        batch_targets = []

    for start, end in zip(starts, ends):
        indices = order[start:end]
        for chunk_start in range(0, indices.shape[0], sample_points):
            target = indices[chunk_start : chunk_start + sample_points]
            model_indices = target
            if target.shape[0] < sample_points:
                model_indices = np.concatenate([target, np.resize(target, sample_points - target.shape[0])])
            batch_inputs.append(normalize_input(xyz_map[model_indices], feature_map[model_indices]))
            batch_targets.append(target.copy())
            if len(batch_inputs) >= batch_size:
                flush()
    flush()
    pred_map.flush()
    counts = np.bincount(np.asarray(pred_map, dtype=np.int64), minlength=2)
    return {
        "cells": int(starts.shape[0]),
        "predicted_counts": {
            "background": int(counts[0]),
            "parking_area": int(counts[1]),
        },
        "predicted_percent": {
            "background": float(counts[0] / max(point_count, 1) * 100.0),
            "parking_area": float(counts[1] / max(point_count, 1) * 100.0),
        },
    }


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, channels = image.shape
    if channels != 3:
        raise ValueError("Expected RGB image")
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.write_bytes(
        b"".join(
            [
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                chunk(b"IDAT", zlib.compress(raw, level=6)),
                chunk(b"IEND", b""),
            ]
        )
    )


def preview_shape(xy_min: list[float], xy_max: list[float], size: int) -> tuple[int, int]:
    span = np.maximum(np.asarray(xy_max, dtype=np.float64) - np.asarray(xy_min, dtype=np.float64), 1e-6)
    if span[0] >= span[1]:
        width = int(size)
        height = max(300, int(round(size * span[1] / span[0])))
    else:
        height = int(size)
        width = max(300, int(round(size * span[0] / span[1])))
    return min(width, size), min(height, size)


def write_binary_prediction_ply(
    cache_dir: Path,
    output: Path,
    preview: Path,
    point_count: int,
    xy_min: list[float],
    xy_max: list[float],
    chunk_size: int,
    preview_size: int,
) -> dict[str, Any]:
    xyz_map = np.memmap(cache_dir / "xyz.float32", mode="r", dtype=np.float32, shape=(point_count, 3))
    pred_map = np.memmap(cache_dir / "pred.uint8", mode="r", dtype=np.uint8, shape=(point_count,))
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = preview_shape(xy_min, xy_max, preview_size)
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    xy_min_arr = np.asarray(xy_min, dtype=np.float64)
    xy_max_arr = np.asarray(xy_max, dtype=np.float64)
    span = np.maximum(xy_max_arr - xy_min_arr, 1e-6)

    out_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u1"),
        ]
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {point_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar label\n"
        "end_header\n"
    ).encode("ascii")
    colors = np.array([[110, 110, 110], [20, 185, 85]], dtype=np.uint8)

    with output.open("wb") as file:
        file.write(header)
        for start in range(0, point_count, chunk_size):
            stop = min(start + chunk_size, point_count)
            xyz = np.asarray(xyz_map[start:stop], dtype=np.float32)
            labels = np.asarray(pred_map[start:stop], dtype=np.uint8)
            rows = np.empty(stop - start, dtype=out_dtype)
            rows["x"] = xyz[:, 0]
            rows["y"] = xyz[:, 1]
            rows["z"] = xyz[:, 2]
            rows["red"] = colors[labels, 0]
            rows["green"] = colors[labels, 1]
            rows["blue"] = colors[labels, 2]
            rows["label"] = labels
            rows.tofile(file)

            px = np.clip(((xyz[:, 0] - xy_min_arr[0]) / span[0] * (width - 1)).astype(np.int64), 0, width - 1)
            py = np.clip(((xy_max_arr[1] - xyz[:, 1]) / span[1] * (height - 1)).astype(np.int64), 0, height - 1)
            image[py, px] = colors[labels]
            if stop % (chunk_size * 10) == 0 or stop == point_count:
                print(f"write: {stop:,}/{point_count:,} points", flush=True)

    write_png(preview, image)
    expected_size = len(header) + point_count * out_dtype.itemsize
    actual_size = output.stat().st_size
    return {
        "output_ply": str(output),
        "preview_png": str(preview),
        "output_format": "binary_little_endian PLY: x y z red green blue label",
        "expected_bytes": int(expected_size),
        "actual_bytes": int(actual_size),
        "byte_size_ok": bool(expected_size == actual_size),
        "preview_width": int(width),
        "preview_height": int(height),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dense full-scene parking segmentation and write a binary labeled PLY.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=float, default=10.0)
    parser.add_argument("--sample-points", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=2_000_000)
    parser.add_argument("--preview-size", type=int, default=2400)
    args = parser.parse_args()

    started = time.time()
    config, model, device = load_model(args.config, args.checkpoint)
    sample_points = int(args.sample_points or config["dataset"].get("sample_points", 4096))
    stage = stage_scene(args.source.resolve(), args.cache_dir.resolve(), args.block_size, args.chunk_size)
    prediction = predict_scene(args.cache_dir.resolve(), stage["points"], model, device, sample_points, args.batch_size)
    output = write_binary_prediction_ply(
        args.cache_dir.resolve(),
        args.output.resolve(),
        args.preview.resolve(),
        stage["points"],
        stage["xy_min"],
        stage["xy_max"],
        args.chunk_size,
        args.preview_size,
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()),
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "block_grid": "absolute floor(xy / block_size), matching the parking dataset builder",
        "block_size": float(args.block_size),
        "sample_points": int(sample_points),
        "batch_size": int(args.batch_size),
        "stage": stage,
        "prediction": prediction,
        "output": output,
        "elapsed_seconds": float(time.time() - started),
    }
    args.summary.resolve().write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
