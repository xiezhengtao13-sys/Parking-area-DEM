from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_config, project_path
from .model import build_model
from .pc_io import PointCloud, read_cloud, write_label_ply
from .preprocess import iter_blocks


def _resolve_device(value: str | None) -> torch.device:
    if value is None or value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(value)


def _normalize_input(xyz: np.ndarray, features: np.ndarray | None) -> np.ndarray:
    local = xyz.astype(np.float32).copy()
    local -= local.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(local, axis=1).max()
    if scale > 0:
        local /= scale
    if features is None:
        return local
    return np.concatenate([local, features.astype(np.float32)], axis=1)


def _predict_batch(model: torch.nn.Module, batch: list[np.ndarray], device: torch.device) -> list[np.ndarray]:
    tensor = torch.from_numpy(np.stack(batch, axis=0)).to(device)
    with torch.no_grad():
        logits = model(tensor)
        pred = logits.argmax(dim=1).detach().cpu().numpy()
    return [pred[i] for i in range(pred.shape[0])]


def predict_cloud(
    model: torch.nn.Module,
    cloud: PointCloud,
    block_size: float,
    sample_points: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    blocks = iter_blocks(cloud.xyz, block_size=block_size, stride=block_size, min_points=1)
    predictions = np.zeros(cloud.xyz.shape[0], dtype=np.int64)
    batch_inputs: list[np.ndarray] = []
    batch_indices: list[np.ndarray] = []

    def flush() -> None:
        nonlocal batch_inputs, batch_indices
        if not batch_inputs:
            return
        batch_pred = _predict_batch(model, batch_inputs, device)
        for pred, indices in zip(batch_pred, batch_indices):
            predictions[indices] = pred[: indices.shape[0]]
        batch_inputs = []
        batch_indices = []

    for indices in blocks:
        for start in range(0, indices.shape[0], sample_points):
            chunk = indices[start : start + sample_points]
            if chunk.shape[0] < sample_points:
                pad = np.resize(chunk, sample_points - chunk.shape[0])
                model_indices = np.concatenate([chunk, pad])
            else:
                model_indices = chunk
            features = cloud.features[model_indices] if cloud.features is not None else None
            batch_inputs.append(_normalize_input(cloud.xyz[model_indices], features))
            batch_indices.append(chunk)
            if len(batch_inputs) >= batch_size:
                flush()
    flush()
    return predictions


def run_inference(config: dict[str, Any], checkpoint_path: str | Path, source_path: str | None, output_path: str | Path) -> Path:
    infer_cfg = config.get("inference", {})
    dataset_cfg = config["dataset"]
    checkpoint_path = project_path(checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    device = _resolve_device(infer_cfg.get("device", "auto"))

    model_cfg = dict(checkpoint.get("model_config", {"name": "pointnet"}))
    model_cfg["dropout"] = 0.0
    model = build_model(
        model_cfg,
        input_channels=int(checkpoint["input_channels"]),
        num_classes=int(checkpoint["num_classes"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    if source_path is not None:
        source = {"path": source_path}
        if Path(source_path).suffix.lower() == ".txt":
            source["type"] = "annotation_file"
    elif "source" in infer_cfg:
        source = dict(infer_cfg["source"])
    elif dataset_cfg.get("raw_clouds"):
        source = dict(dataset_cfg["raw_clouds"][0])
    elif dataset_cfg.get("annotation_roots"):
        annotation_dir_name = str(dataset_cfg.get("annotation_dir_name", "Annotations"))
        first_annotation_dir = None
        for root_value in dataset_cfg["annotation_roots"]:
            root = project_path(root_value)
            first_annotation_dir = next((path for path in sorted(root.rglob(annotation_dir_name)) if path.is_dir()), None)
            if first_annotation_dir is not None:
                break
        if first_annotation_dir is None:
            raise FileNotFoundError("No annotation directory found for inference.")
        source = {"type": "annotation_dir", "path": str(first_annotation_dir)}
    else:
        raise ValueError("No inference source found. Pass --source or configure inference.source.")
    source.pop("label_field", None)
    source.pop("label_column", None)
    source["load_labels"] = False
    cloud = read_cloud(source, default_feature_fields=list(dataset_cfg.get("feature_fields", [])))

    labels = predict_cloud(
        model=model,
        cloud=cloud,
        block_size=float(dataset_cfg.get("block_size", 10.0)),
        sample_points=int(dataset_cfg.get("sample_points", 4096)),
        batch_size=int(infer_cfg.get("batch_size", config.get("training", {}).get("batch_size", 8))),
        device=device,
    )

    output_path = project_path(output_path)
    if output_path.suffix.lower() == ".npz":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, xyz=cloud.xyz.astype(np.float32), labels=labels.astype(np.int64))
    else:
        max_ply_points = int(infer_cfg.get("max_ply_points", 1000000))
        if cloud.xyz.shape[0] > max_ply_points:
            rng = np.random.default_rng(42)
            keep = np.sort(rng.choice(cloud.xyz.shape[0], size=max_ply_points, replace=False))
            write_label_ply(output_path, cloud.xyz[keep], labels[keep])
            np.savez(output_path.with_suffix(".npz"), xyz=cloud.xyz.astype(np.float32), labels=labels.astype(np.int64))
        else:
            write_label_ply(output_path, cloud.xyz, labels)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run point cloud segmentation inference.")
    parser.add_argument("--config", default="configs/girder_bridge_pointnet.json")
    parser.add_argument("--checkpoint", default="runs/girder_bridge_pointnet_cuda_80_10_10_bs256_ep100/best_model.pt")
    parser.add_argument("--source", default=None, help="Optional source point cloud path.")
    parser.add_argument("--output", default="runs/girder_bridge_pointnet_cuda_80_10_10_bs256_ep100/prediction.ply")
    args = parser.parse_args()
    config = load_config(args.config)
    out = run_inference(config, args.checkpoint, args.source, args.output)
    print(f"Wrote predictions: {out}")


if __name__ == "__main__":
    main()
