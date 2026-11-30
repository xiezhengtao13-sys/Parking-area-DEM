from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import ensure_dir, load_config, project_path
from .dataset import PointBlockDataset, normalize_label_mapping
from .metrics import confusion_matrix, summarize_confusion
from .model import build_model


def _seed_everything(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """Seed Python, NumPy and Torch. Only called when training.seed is set explicitly,
    so configs that omit it keep their previous (unseeded) behaviour."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    info = {"seed": seed, "deterministic_requested": bool(deterministic)}
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            info["deterministic_algorithms"] = True
        except Exception as exc:  # pragma: no cover - depends on torch build
            info["deterministic_algorithms"] = f"unavailable: {exc}"
    info["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    info["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
    return info


def _hardware_info(device: torch.device) -> dict[str, Any]:
    info = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
    }
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update({
            "gpu_name": torch.cuda.get_device_name(idx),
            "gpu_total_memory_mb": round(props.total_memory / 2 ** 20, 1),
            "gpu_capability": f"{props.major}.{props.minor}",
            "gpu_multi_processor_count": props.multi_processor_count,
            "driver": os.environ.get("NVIDIA_DRIVER_VERSION", "see nvidia-smi"),
        })
    return info


def _resolve_device(value: str | None) -> torch.device:
    if value is None or value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(value)


def _load_label_map(processed_dir: Path) -> dict[str, Any]:
    with (processed_dir / "label_map.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _class_weights(
    dataset: PointBlockDataset,
    num_classes: int,
    power: float = 1.0,
) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for file in dataset.files:
        labels = dataset.labels_for_file(file)
        counts += np.bincount(labels.reshape(-1), minlength=num_classes)
    weights = (counts.sum() / np.maximum(counts, 1)) ** power
    weights = weights / weights.mean()
    return torch.from_numpy(weights.astype(np.float32))


def _domain_balanced_sampler(
    dataset: PointBlockDataset,
    seed: int,
) -> WeightedRandomSampler:
    domains: list[str] = []
    for file in dataset.files:
        with np.load(file, allow_pickle=False) as data:
            domains.append(str(data["domain"]))
    domain_counts = {domain: domains.count(domain) for domain in set(domains)}
    if len(domain_counts) < 2:
        raise ValueError(
            "training.domain_sampling='balanced' requires at least two training domains."
        )
    weights = torch.tensor(
        [1.0 / domain_counts[domain] for domain in domains], dtype=torch.double
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def _effective_label_map(dataset_cfg: dict[str, Any], source_label_map: dict[str, Any]) -> dict[str, Any]:
    mapping = normalize_label_mapping(dataset_cfg.get("label_mapping"))
    if mapping is None:
        return source_label_map
    num_classes = int(mapping.max()) + 1
    configured_names = dataset_cfg.get("class_names", {})
    class_names = {
        str(index): configured_names.get(str(index), configured_names.get(index, f"class_{index}"))
        for index in range(num_classes)
    }
    label_to_id = dataset_cfg.get("label_to_id") or {
        name: int(index) for index, name in class_names.items()
    }
    return {
        "label_to_id": label_to_id,
        "id_to_label": {str(index): name for name, index in label_to_id.items()},
        "class_names": class_names,
        "source_label_map": source_label_map,
        "source_to_target": mapping.tolist(),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> dict[str, Any]:
    model.eval()
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    loss_total = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for points, labels in loader:
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(points)
            loss = criterion(logits, labels)
            loss_total += float(loss.item()) * points.shape[0]
            pred = logits.argmax(dim=1).detach().cpu().numpy()
            matrix += confusion_matrix(pred, labels.detach().cpu().numpy(), num_classes)
    metrics = summarize_confusion(matrix)
    metrics["loss"] = loss_total / max(len(loader.dataset), 1)
    return metrics


def train(config: dict[str, Any]) -> Path:
    dataset_cfg = config["dataset"]
    train_cfg = config["training"]
    processed_dir = project_path(dataset_cfg["processed_dir"])
    run_dir = ensure_dir(train_cfg.get("run_dir", "runs/aqueduct_pointnet"))
    source_label_map = _load_label_map(processed_dir)
    label_map = _effective_label_map(dataset_cfg, source_label_map)
    num_classes = len(label_map["label_to_id"])
    label_mapping = dataset_cfg.get("label_mapping")
    class_weight_power = float(train_cfg.get("class_weight_power", 1.0))
    if class_weight_power < 0:
        raise ValueError("training.class_weight_power must be non-negative.")

    train_set = PointBlockDataset(
        processed_dir,
        "train",
        augment=bool(train_cfg.get("augment", True)),
        label_mapping=label_mapping,
        domains=train_cfg.get("train_domains"),
        label_edits_dir=dataset_cfg.get("label_edits_dir"),
    )
    val_set = PointBlockDataset(
        processed_dir,
        "val",
        augment=False,
        label_mapping=label_mapping,
        label_edits_dir=dataset_cfg.get("label_edits_dir"),
    )
    input_channels = train_set.feature_dim
    device = _resolve_device(train_cfg.get("device", "auto"))

    # Opt-in reproducibility + provenance.
    # Gated on a DEDICATED key, not on training.seed: training.seed already existed and is
    # consumed by _domain_balanced_sampler, and three bridge configs set it. Reusing it would
    # silently change those runs' behaviour, so global seeding requires training.seed_everything.
    seed_info: dict[str, Any] | None = None
    if train_cfg.get("seed_everything") is not None:
        seed_info = _seed_everything(int(train_cfg["seed_everything"]),
                                     bool(train_cfg.get("deterministic", False)))
        print(f"Seeded run: {seed_info}", flush=True)
    hardware = _hardware_info(device)
    print(f"Hardware: {hardware}", flush=True)
    run_started = datetime.now(timezone.utc)
    run_t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    domain_sampling = str(train_cfg.get("domain_sampling", "natural")).lower()
    if domain_sampling not in {"natural", "balanced"}:
        raise ValueError("training.domain_sampling must be 'natural' or 'balanced'.")
    train_sampler = (
        _domain_balanced_sampler(train_set, int(train_cfg.get("seed", 0)))
        if domain_sampling == "balanced"
        else None
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model_cfg = dict(config.get("model", {"name": "pointnet"}))
    model_cfg.setdefault("dropout", train_cfg.get("dropout", 0.3))
    model = build_model(model_cfg, input_channels=input_channels, num_classes=num_classes).to(device)
    initial_checkpoint = train_cfg.get("initial_checkpoint")
    if initial_checkpoint:
        initial_path = project_path(initial_checkpoint)
        try:
            initial_payload = torch.load(initial_path, map_location="cpu", weights_only=False)
        except TypeError:
            initial_payload = torch.load(initial_path, map_location="cpu")
        if int(initial_payload["input_channels"]) != input_channels:
            raise ValueError("Initial checkpoint input channels do not match the dataset.")
        if int(initial_payload["num_classes"]) != num_classes:
            raise ValueError("Initial checkpoint class count does not match the dataset.")
        model.load_state_dict(initial_payload["model_state"])
        print(f"Loaded initial checkpoint: {initial_path}", flush=True)

    trainable_prefixes = tuple(train_cfg.get("trainable_prefixes", ()))
    if trainable_prefixes:
        trainable_parameters = []
        for name, parameter in model.named_parameters():
            parameter.requires_grad = any(
                name == prefix or name.startswith(f"{prefix}.")
                for prefix in trainable_prefixes
            )
            if parameter.requires_grad:
                trainable_parameters.append(parameter)
        if not trainable_parameters:
            raise ValueError(
                f"No parameters matched training.trainable_prefixes={trainable_prefixes}."
            )
        print(
            "Trainable parameter prefixes: " + ", ".join(trainable_prefixes),
            flush=True,
        )
    else:
        trainable_parameters = list(model.parameters())

    weights_mode = train_cfg.get("class_weights", "auto")
    weights = (
        _class_weights(train_set, num_classes, class_weight_power).to(device)
        if weights_mode == "auto"
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(train_cfg.get("learning_rate", 0.001)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0001)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(train_cfg.get("epochs", 50))),
        eta_min=float(train_cfg.get("min_learning_rate", 1e-5)),
    )
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    best_miou = -1.0
    best_path = run_dir / "best_model.pt"
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    history: list[dict[str, Any]] = []
    epochs = int(train_cfg.get("epochs", 50))

    for epoch in range(1, epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        if trainable_prefixes:
            for child_name, child in model.named_children():
                if not any(
                    prefix == child_name or prefix.startswith(f"{child_name}.")
                    for prefix in trainable_prefixes
                ):
                    child.eval()
        running_loss = 0.0
        for points, labels in train_loader:
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(points)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * points.shape[0]

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - epoch_t0
        train_loss = running_loss / max(len(train_loader.dataset), 1)
        val_metrics = evaluate(model, val_loader, device, num_classes)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_t0
        record = {
            "epoch": epoch,
            "epochs": epochs,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_mean_iou": val_metrics["mean_iou"],
            "best_val_mean_iou": max(best_miou, float(val_metrics["mean_iou"])),
            "is_best": float(val_metrics["mean_iou"]) > best_miou,
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": round(epoch_seconds, 4),
            "train_seconds": round(train_seconds, 4),
            "val_seconds": round(epoch_seconds - train_seconds, 4),
            "elapsed_seconds": round(time.perf_counter() - run_t0, 3),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "peak_memory_mb": (round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 2)
                               if device.type == "cuda" else None),
        }
        current_miou = float(val_metrics["mean_iou"])
        is_best = record["is_best"]
        history.append(record)
        print(
            (
                f"epoch {epoch}/{epochs} "
                f"train_loss={train_loss:.6f} "
                f"val_loss={float(val_metrics['loss']):.6f} "
                f"val_acc={float(val_metrics['accuracy']):.6f} "
                f"val_mIoU={current_miou:.6f} "
                f"best_mIoU={record['best_val_mean_iou']:.6f} "
                f"lr={record['lr']:.8f}"
            ),
            flush=True,
        )

        if is_best:
            best_miou = current_miou
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_channels": input_channels,
                    "num_classes": num_classes,
                    "label_map": label_map,
                    "model_config": model_cfg,
                    "epoch": epoch,
                    "best_val_mean_iou": best_miou,
                    "config": config,
                    "hardware": hardware,
                    "seed_info": seed_info,
                    "started_utc": run_started.isoformat(timespec="seconds"),
                    "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "elapsed_seconds_at_save": round(time.perf_counter() - run_t0, 3),
                },
                best_path,
            )
            print(f"Saved best checkpoint: {best_path}", flush=True)

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

        history_path = run_dir / "history.json"
        tmp_history_path = run_dir / "history.json.tmp"
        with tmp_history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        tmp_history_path.replace(history_path)

    run_finished = datetime.now(timezone.utc)
    wall_seconds = time.perf_counter() - run_t0
    epoch_times = [r["epoch_seconds"] for r in history if r.get("epoch_seconds") is not None]
    run_meta = {
        "run_dir": str(run_dir),
        "config_path": config.get("_config_path"),
        "model_config": model_cfg,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "dataset": {
            "processed_dir": str(processed_dir),
            "train_samples": len(train_set),
            "val_samples": len(val_set),
            "input_channels": input_channels,
            "num_classes": num_classes,
            "sample_points": int(dataset_cfg.get("sample_points", 0)) or None,
            "split_seed": dataset_cfg.get("seed"),
        },
        "training": {
            "epochs_planned": epochs,
            "epochs_completed": len(history),
            "best_epoch": max(history, key=lambda r: r["val_mean_iou"])["epoch"] if history else None,
            "best_val_mean_iou": best_miou,
            "batch_size": int(train_cfg.get("batch_size", 8)),
            "learning_rate": float(train_cfg.get("learning_rate", 0.001)),
            "amp": amp_enabled,
            "augment": bool(train_cfg.get("augment", True)),
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
        },
        "seed_info": seed_info,
        "hardware": hardware,
        "timing": {
            "started_utc": run_started.isoformat(timespec="seconds"),
            "finished_utc": run_finished.isoformat(timespec="seconds"),
            "wall_clock_seconds": round(wall_seconds, 3),
            "wall_clock_hours": round(wall_seconds / 3600.0, 5),
            "epoch_seconds_mean": round(float(np.mean(epoch_times)), 4) if epoch_times else None,
            "epoch_seconds_sd": round(float(np.std(epoch_times, ddof=1)), 4) if len(epoch_times) > 1 else None,
            "epoch_seconds_min": round(float(np.min(epoch_times)), 4) if epoch_times else None,
            "epoch_seconds_max": round(float(np.max(epoch_times)), 4) if epoch_times else None,
        },
        "peak_memory_mb": (round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 2)
                           if device.type == "cuda" else None),
        "peak_memory_reserved_mb": (round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 2)
                                    if device.type == "cuda" else None),
        "best_checkpoint": str(best_path),
    }
    with (run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)
    print("Run metadata: " + json.dumps(run_meta["timing"]), flush=True)

    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a point cloud segmentation model.")
    parser.add_argument("--config", default="configs/girder_bridge_pointnet.json")
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = train(config)
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
