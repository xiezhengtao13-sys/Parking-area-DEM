from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import project_path


BRIDGE_BINARY_LABEL_MAPPING = (0, 0, 1, 1, 1, 1, 0, 1)
BRIDGE_BINARY_CLASS_NAMES = {"0": "unbridges", "1": "bridges"}
RAILING_SEMANTIC_LABEL = 5


def load_bridge_label_override(
    source_file: Path,
    split: str,
    label_edits_dir: Path | None,
    expected_points: int,
) -> np.ndarray | None:
    if label_edits_dir is None:
        return None
    edit_path = label_edits_dir / split / f"{source_file.stem}.npz"
    if not edit_path.is_file():
        return None
    with np.load(edit_path, allow_pickle=False) as edit:
        if "bridge_labels" not in edit:
            raise ValueError(f"Label edit is missing bridge_labels: {edit_path}")
        labels = edit["bridge_labels"].astype(np.int64)
        recorded_points = int(edit.get("source_point_count", expected_points))
    if labels.ndim != 1 or len(labels) != expected_points or recorded_points != expected_points:
        raise ValueError(
            f"Label edit point count does not match {source_file}: "
            f"labels={len(labels)}, recorded={recorded_points}, expected={expected_points}"
        )
    if labels.size and not np.all((labels == 0) | (labels == 1)):
        raise ValueError(f"Binary label edit contains values other than 0/1: {edit_path}")
    return labels


def normalize_label_mapping(label_mapping: list[int] | tuple[int, ...] | np.ndarray | None) -> np.ndarray | None:
    if label_mapping is None:
        return None
    mapping = np.asarray(label_mapping, dtype=np.int64)
    if mapping.ndim != 1 or not len(mapping):
        raise ValueError("label_mapping must be a non-empty one-dimensional sequence.")
    if np.any(mapping < 0):
        raise ValueError("label_mapping cannot contain negative target labels.")
    target_labels = np.unique(mapping)
    if not np.array_equal(target_labels, np.arange(int(target_labels[-1]) + 1)):
        raise ValueError(f"label_mapping target IDs must be contiguous from zero, found {target_labels.tolist()}.")
    return mapping


def remap_labels(labels: np.ndarray, label_mapping: np.ndarray | None) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if label_mapping is None:
        return labels
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= len(label_mapping)):
        raise ValueError(
            f"Source labels must be in [0, {len(label_mapping) - 1}], "
            f"found [{int(labels.min())}, {int(labels.max())}]."
        )
    return label_mapping[labels]


def enforce_railing_bridge(source_labels: np.ndarray, binary_labels: np.ndarray) -> np.ndarray:
    """Apply the Stage-B binary policy: semantic railing is bridge."""
    result = np.asarray(binary_labels, dtype=np.int64).copy()
    source = np.asarray(source_labels, dtype=np.int64)
    if source.shape != result.shape:
        raise ValueError("Source semantic labels and binary labels must have identical shapes.")
    result[source == RAILING_SEMANTIC_LABEL] = 1
    return result


class PointBlockDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        augment: bool = False,
        cache: bool = False,
        label_mapping: list[int] | tuple[int, ...] | np.ndarray | None = None,
        domains: list[str] | tuple[str, ...] | set[str] | None = None,
        label_edits_dir: str | Path | None = None,
    ) -> None:
        self.root = project_path(root)
        self.split = split
        self.files = sorted((self.root / split).glob("*.npz"))
        self.domains = frozenset(domains or ())
        if self.domains:
            filtered: list[Path] = []
            for path in self.files:
                with np.load(path, allow_pickle=False) as data:
                    domain = str(data["domain"])
                if domain in self.domains:
                    filtered.append(path)
            self.files = filtered
        if not self.files:
            domain_suffix = f" for domains {sorted(self.domains)}" if self.domains else ""
            raise FileNotFoundError(
                f"No prepared samples found in {self.root / split}{domain_suffix}"
            )
        self.augment = augment
        self.cache = cache
        self.label_mapping = normalize_label_mapping(label_mapping)
        self.label_edits_dir = project_path(label_edits_dir) if label_edits_dir else None
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}

    def __len__(self) -> int:
        return len(self.files)

    @property
    def feature_dim(self) -> int:
        points, _labels = self[0]
        return int(points.shape[1])

    def _load(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self.cache and index in self._cache:
            return self._cache[index]
        with np.load(self.files[index], allow_pickle=False) as data:
            points = data["points"].astype(np.float32)
            labels = data["labels"].astype(np.int64)
            features = data["features"].astype(np.float32) if "features" in data else None
        if self.cache:
            self._cache[index] = (points, labels, features)
        return points, labels, features

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        points, labels, features = self._load(index)
        labels = self.labels_for_file(self.files[index], labels)
        xyz = points.copy()

        if self.augment:
            theta = random.uniform(0, 2 * np.pi)
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            rotation = np.array(
                [[cos_theta, -sin_theta, 0.0], [sin_theta, cos_theta, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            xyz = xyz @ rotation.T
            xyz *= random.uniform(0.95, 1.05)
            xyz += torch.empty(xyz.shape, dtype=torch.float32).normal_(0.0, 0.005).numpy()

        xyz = xyz - xyz.mean(axis=0, keepdims=True)
        scale = np.linalg.norm(xyz, axis=1).max()
        if scale > 0:
            xyz = xyz / scale

        if features is not None:
            model_input = np.concatenate([xyz, features], axis=1)
        else:
            model_input = xyz
        return torch.from_numpy(model_input.astype(np.float32)), torch.from_numpy(labels.astype(np.int64))

    def remap_labels(self, labels: np.ndarray) -> np.ndarray:
        return remap_labels(labels, self.label_mapping)

    def labels_for_file(
        self,
        source_file: Path,
        source_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        if source_labels is None:
            with np.load(source_file, allow_pickle=False) as data:
                source_labels = data["labels"].astype(np.int64)
        override = (
            load_bridge_label_override(
                source_file,
                self.split,
                self.label_edits_dir,
                len(source_labels),
            )
            if self.label_mapping is not None
            else None
        )
        labels = override if override is not None else self.remap_labels(source_labels)
        if self.label_mapping is not None and np.array_equal(
            self.label_mapping, np.asarray(BRIDGE_BINARY_LABEL_MAPPING, dtype=np.int64)
        ):
            labels = enforce_railing_bridge(source_labels, labels)
        return labels
