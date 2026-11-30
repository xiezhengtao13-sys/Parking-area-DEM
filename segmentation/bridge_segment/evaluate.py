from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import load_config, project_path
from .dataset import PointBlockDataset
from .model import build_model
from .train import _resolve_device, evaluate as evaluate_model


def _checkpoint_path(config: dict[str, Any], value: str | None) -> Path:
    if value:
        return project_path(value)
    return project_path(config["training"]["run_dir"]) / "best_model.pt"


def run_evaluation(config: dict[str, Any], checkpoint: str | None, split: str) -> dict[str, Any]:
    processed_dir = project_path(config["dataset"]["processed_dir"])
    train_cfg = config["training"]
    checkpoint_path = _checkpoint_path(config, checkpoint)
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")

    device = _resolve_device(train_cfg.get("device", "auto"))
    dataset = PointBlockDataset(
        processed_dir,
        split,
        augment=False,
        label_mapping=config["dataset"].get("label_mapping"),
        label_edits_dir=config["dataset"].get("label_edits_dir"),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model_cfg = dict(payload.get("model_config", {"name": "pointnet"}))
    model_cfg["dropout"] = 0.0
    model = build_model(
        model_cfg,
        input_channels=int(payload["input_channels"]),
        num_classes=int(payload["num_classes"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    metrics = evaluate_model(model, loader, device, int(payload["num_classes"]))

    class_names = payload["label_map"].get("class_names", {})
    metrics["split"] = split
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["samples"] = len(dataset)
    metrics["class_iou"] = {
        class_names.get(str(index), f"class_{index}"): value
        for index, value in enumerate(metrics.pop("iou"))
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation checkpoint.")
    parser.add_argument("--config", default="configs/girder_bridge_pointnet.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    metrics = run_evaluation(load_config(args.config), args.checkpoint, args.split)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
