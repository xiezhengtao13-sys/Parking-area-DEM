from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np

from .config import project_path


@dataclass(frozen=True)
class PCDHeader:
    fields: list[str]
    sizes: list[int]
    types: list[str]
    counts: list[int]
    width: int
    height: int
    points: int
    data: str
    data_offset: int
    lines: list[str]


@dataclass
class PointCloud:
    xyz: np.ndarray
    features: np.ndarray | None
    labels: np.ndarray | None
    feature_names: list[str]
    source_path: Path


@dataclass(frozen=True)
class PLYHeader:
    format: str
    vertex_count: int
    properties: list[tuple[str, str]]
    data_offset: int
    lines: list[str]


def read_pcd_header(path: str | Path) -> PCDHeader:
    path = project_path(path)
    lines: list[str] = []
    with path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"PCD header ended before DATA line: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            if line.upper().startswith("DATA"):
                data_offset = f.tell()
                break

    values: dict[str, list[str]] = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        values[parts[0].upper()] = parts[1:]

    fields = values.get("FIELDS")
    sizes = [int(v) for v in values.get("SIZE", [])]
    types = values.get("TYPE", [])
    counts = [int(v) for v in values.get("COUNT", [])]
    if not fields or not sizes or not types:
        raise ValueError(f"PCD is missing FIELDS/SIZE/TYPE: {path}")
    if not counts:
        counts = [1] * len(fields)
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise ValueError(f"PCD field metadata lengths do not match: {path}")

    width = int(values.get("WIDTH", ["0"])[0])
    height = int(values.get("HEIGHT", ["1"])[0])
    points = int(values.get("POINTS", [str(width * height)])[0])
    data = values.get("DATA", [""])[0].lower()
    return PCDHeader(fields, sizes, types, counts, width, height, points, data, data_offset, lines)


def _dtype_for_pcd_field(type_code: str, size: int) -> str:
    type_code = type_code.upper()
    if type_code == "F":
        if size == 4:
            return "<f4"
        if size == 8:
            return "<f8"
    if type_code == "I":
        return {1: "i1", 2: "<i2", 4: "<i4", 8: "<i8"}[size]
    if type_code == "U":
        return {1: "u1", 2: "<u2", 4: "<u4", 8: "<u8"}[size]
    raise ValueError(f"Unsupported PCD field type/size: {type_code}{size}")


def _unique_name(name: str, used: set[str]) -> str:
    candidate = name
    index = 1
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _pcd_dtype(header: PCDHeader) -> np.dtype:
    used: set[str] = set()
    dtype_fields: list[tuple[str, Any] | tuple[str, Any, tuple[int, ...]]] = []
    for field, size, type_code, count in zip(header.fields, header.sizes, header.types, header.counts):
        name = _unique_name(field, used)
        dtype = np.dtype(_dtype_for_pcd_field(type_code, size))
        if count == 1:
            dtype_fields.append((name, dtype))
        else:
            dtype_fields.append((name, dtype, (count,)))
    return np.dtype(dtype_fields)


def read_pcd(path: str | Path) -> tuple[np.ndarray, PCDHeader]:
    path = project_path(path)
    header = read_pcd_header(path)
    dtype = _pcd_dtype(header)
    with path.open("rb") as f:
        f.seek(header.data_offset)
        if header.data == "binary":
            data = np.fromfile(f, dtype=dtype, count=header.points)
        elif header.data == "ascii":
            matrix = np.loadtxt(f, dtype=np.float32, max_rows=header.points)
            data = np.zeros(matrix.shape[0], dtype=dtype)
            col = 0
            for name in dtype.names or []:
                shape = dtype[name].shape
                count = int(np.prod(shape)) if shape else 1
                values = matrix[:, col : col + count]
                data[name] = values[:, 0] if count == 1 else values.reshape((matrix.shape[0],) + shape)
                col += count
        else:
            raise ValueError(f"Unsupported PCD DATA type '{header.data}' in {path}")
    return data, header


def decode_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 1:
        rgb = rgb.reshape(-1)
    if rgb.dtype.kind == "f":
        packed = np.ascontiguousarray(rgb.astype(np.float32)).view(np.uint32)
    elif rgb.dtype.kind in {"u", "i"}:
        packed = rgb.astype(np.uint32)
    else:
        raise ValueError(f"Unsupported rgb dtype: {rgb.dtype}")
    out = np.empty((packed.shape[0], 3), dtype=np.float32)
    out[:, 0] = ((packed >> 16) & 255) / 255.0
    out[:, 1] = ((packed >> 8) & 255) / 255.0
    out[:, 2] = (packed & 255) / 255.0
    return out


def _field_array(records: np.ndarray, name: str) -> np.ndarray:
    names = records.dtype.names or ()
    if name not in names:
        raise KeyError(f"Field '{name}' is not available. Available fields: {', '.join(names)}")
    values = records[name]
    if values.ndim > 1 and values.shape[1] == 1:
        values = values[:, 0]
    return np.asarray(values)


def _extract_features(records: np.ndarray, feature_fields: list[str]) -> tuple[np.ndarray | None, list[str]]:
    chunks: list[np.ndarray] = []
    names: list[str] = []
    available = set(records.dtype.names or ())

    for field in feature_fields:
        if field == "rgb":
            if "rgb" not in available:
                raise KeyError("Feature 'rgb' requested but the cloud has no rgb field.")
            chunks.append(decode_rgb(_field_array(records, "rgb")))
            names.extend(["red", "green", "blue"])
            continue

        values = _field_array(records, field).astype(np.float32)
        if values.ndim == 1:
            values = values[:, None]
            names.append(field)
        else:
            values = values.reshape(values.shape[0], -1)
            names.extend([f"{field}_{i}" for i in range(values.shape[1])])
        chunks.append(values)

    if not chunks:
        return None, []
    return np.concatenate(chunks, axis=1).astype(np.float32), names


def annotation_class_name(path: str | Path) -> str:
    stem = Path(path).stem
    stem = re.sub(r"-\d{3}$", "", stem)
    return re.sub(r"_\d+$", "", stem)


def read_annotation_file(
    path: str | Path,
    feature_fields: list[str] | None = None,
    class_to_id: dict[str, int] | None = None,
    load_labels: bool = True,
) -> PointCloud:
    path = project_path(path)
    feature_fields = feature_fields or ["rgb"]
    values = np.loadtxt(path, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] < 3:
        raise ValueError(f"Annotation file must have at least xyz columns: {path}")

    xyz = values[:, :3].astype(np.float32)
    if "rgb" in feature_fields:
        if values.shape[1] < 6:
            raise ValueError(f"Feature 'rgb' requested but annotation file has fewer than 6 columns: {path}")
        features = (np.clip(values[:, 3:6], 0, 255) / 255.0).astype(np.float32)
        feature_names = ["red", "green", "blue"]
    else:
        features = None
        feature_names = []

    labels: np.ndarray | None
    if load_labels:
        class_name = annotation_class_name(path)
        if class_to_id is not None:
            if class_name not in class_to_id:
                class_to_id[class_name] = len(class_to_id)
            labels = np.full(xyz.shape[0], class_to_id[class_name], dtype=np.int64)
        else:
            labels = np.full(xyz.shape[0], class_name)
    else:
        labels = None

    return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=feature_names, source_path=path)


def read_annotation_dir(
    path: str | Path,
    feature_fields: list[str] | None = None,
    class_to_id: dict[str, int] | None = None,
    load_labels: bool = True,
) -> PointCloud:
    path = project_path(path)
    annotation_dir = path if path.name.lower() == "annotations" else path / "Annotations"
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")

    feature_fields = feature_fields or ["rgb"]
    files = sorted(annotation_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No annotation txt files found in {annotation_dir}")

    xyz_chunks: list[np.ndarray] = []
    rgb_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    string_label_chunks: list[np.ndarray] = []

    for file in files:
        values = np.loadtxt(file, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] < 3:
            raise ValueError(f"Annotation file must have at least xyz columns: {file}")
        xyz_chunks.append(values[:, :3])

        if "rgb" in feature_fields:
            if values.shape[1] < 6:
                raise ValueError(f"Feature 'rgb' requested but annotation file has fewer than 6 columns: {file}")
            rgb_chunks.append(np.clip(values[:, 3:6], 0, 255) / 255.0)

        if load_labels:
            class_name = annotation_class_name(file)
            if class_to_id is not None:
                if class_name not in class_to_id:
                    class_to_id[class_name] = len(class_to_id)
                label_chunks.append(np.full(values.shape[0], class_to_id[class_name], dtype=np.int64))
            else:
                string_label_chunks.append(np.full(values.shape[0], class_name))

    xyz = np.concatenate(xyz_chunks, axis=0).astype(np.float32)
    if "rgb" in feature_fields:
        features = np.concatenate(rgb_chunks, axis=0).astype(np.float32)
        feature_names = ["red", "green", "blue"]
    else:
        features = None
        feature_names = []

    labels: np.ndarray | None
    if not load_labels:
        labels = None
    elif class_to_id is not None:
        labels = np.concatenate(label_chunks, axis=0)
    else:
        labels = np.concatenate(string_label_chunks, axis=0)

    return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=feature_names, source_path=annotation_dir)


def read_ply_header(path: str | Path) -> PLYHeader:
    path = project_path(path)
    lines: list[str] = []
    ply_format = ""
    vertex_count = 0
    properties: list[tuple[str, str]] = []
    in_vertex = False
    with path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"PLY header ended before end_header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "format":
                ply_format = parts[1]
            elif len(parts) >= 3 and parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and len(parts) >= 3 and parts[0] == "property":
                if parts[1] == "list":
                    raise ValueError(f"PLY list properties are not supported for vertices: {path}")
                properties.append((parts[2], parts[1]))
            elif line == "end_header":
                return PLYHeader(ply_format, vertex_count, properties, f.tell(), lines)


def _dtype_for_ply_property(property_type: str, ply_format: str) -> str:
    endian = ">" if ply_format == "binary_big_endian" else "<"
    mapping = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": f"{endian}i2",
        "ushort": f"{endian}u2",
        "int16": f"{endian}i2",
        "uint16": f"{endian}u2",
        "int": f"{endian}i4",
        "uint": f"{endian}u4",
        "int32": f"{endian}i4",
        "uint32": f"{endian}u4",
        "float": f"{endian}f4",
        "float32": f"{endian}f4",
        "double": f"{endian}f8",
        "float64": f"{endian}f8",
    }
    if property_type not in mapping:
        raise ValueError(f"Unsupported PLY property type: {property_type}")
    return mapping[property_type]


def read_ply(path: str | Path) -> tuple[np.ndarray, PLYHeader]:
    path = project_path(path)
    header = read_ply_header(path)
    if header.format == "ascii":
        with path.open("rb") as f:
            f.seek(header.data_offset)
            matrix = np.loadtxt(f, dtype=np.float32, max_rows=header.vertex_count)
        dtype = np.dtype([(name, np.float32) for name, _kind in header.properties])
        records = np.zeros(matrix.shape[0], dtype=dtype)
        for column, (name, _kind) in enumerate(header.properties):
            records[name] = matrix[:, column]
        return records, header
    if header.format not in {"binary_little_endian", "binary_big_endian"}:
        raise ValueError(f"Unsupported PLY format '{header.format}' in {path}")
    dtype = np.dtype([(name, _dtype_for_ply_property(kind, header.format)) for name, kind in header.properties])
    with path.open("rb") as f:
        f.seek(header.data_offset)
        records = np.fromfile(f, dtype=dtype, count=header.vertex_count)
    return records, header


def read_ply_cloud(source: dict[str, Any]) -> PointCloud:
    path = project_path(source["path"])
    records, _header = read_ply(path)
    xyz = np.column_stack(
        [
            _field_array(records, source.get("x_field", "x")),
            _field_array(records, source.get("y_field", "y")),
            _field_array(records, source.get("z_field", "z")),
        ]
    ).astype(np.float32)

    feature_fields = list(source.get("feature_fields", ["rgb"]))
    chunks: list[np.ndarray] = []
    names: list[str] = []
    if "rgb" in feature_fields:
        chunks.append(
            np.column_stack(
                [
                    _field_array(records, source.get("red_field", "red")),
                    _field_array(records, source.get("green_field", "green")),
                    _field_array(records, source.get("blue_field", "blue")),
                ]
            ).astype(np.float32)
            / 255.0
        )
        names.extend(["red", "green", "blue"])
    for field in feature_fields:
        if field == "rgb":
            continue
        values = _field_array(records, field).astype(np.float32)
        if values.ndim == 1:
            chunks.append(values[:, None])
            names.append(field)
        else:
            flat = values.reshape(values.shape[0], -1)
            chunks.append(flat)
            names.extend([f"{field}_{index}" for index in range(flat.shape[1])])
    features = np.concatenate(chunks, axis=1).astype(np.float32) if chunks else None
    label_field = source.get("label_field")
    labels = _field_array(records, label_field) if label_field else None
    return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=names, source_path=path)


def read_cloud(source: dict[str, Any] | str | Path, default_feature_fields: list[str] | None = None) -> PointCloud:
    if isinstance(source, (str, Path)):
        source = {"path": str(source)}
    path = project_path(source["path"])

    source_type = str(source.get("type", "")).lower()
    if source_type in {"annotation_file", "annotation_txt"}:
        return read_annotation_file(
            path,
            feature_fields=list(source.get("feature_fields", default_feature_fields or ["rgb"])),
            class_to_id=source.get("class_to_id"),
            load_labels=bool(source.get("load_labels", True)),
        )

    if source_type in {"annotation_dir", "annotations", "s3dis"} or path.is_dir():
        return read_annotation_dir(
            path,
            feature_fields=list(source.get("feature_fields", default_feature_fields or ["rgb"])),
            class_to_id=source.get("class_to_id"),
            load_labels=bool(source.get("load_labels", True)),
        )

    suffix = path.suffix.lower()

    if suffix == ".ply":
        source = dict(source)
        source.setdefault("feature_fields", default_feature_fields or ["rgb"])
        return read_ply_cloud(source)

    if suffix == ".pcd":
        records, _header = read_pcd(path)
        xyz = np.column_stack(
            [
                _field_array(records, source.get("x_field", "x")),
                _field_array(records, source.get("y_field", "y")),
                _field_array(records, source.get("z_field", "z")),
            ]
        ).astype(np.float32)
        feature_fields = source.get("feature_fields", default_feature_fields or [])
        features, feature_names = _extract_features(records, list(feature_fields))
        label_field = source.get("label_field")
        labels = _field_array(records, label_field) if label_field else None
        return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=feature_names, source_path=path)

    if suffix == ".bin":
        dtype = np.dtype(source.get("dtype", "float32"))
        feature_dim = int(source.get("feature_dim", source.get("bin_feature_dim", 4)))
        data = np.fromfile(path, dtype=dtype)
        if data.size % feature_dim != 0:
            raise ValueError(f"{path} has {data.size} values, not divisible by feature_dim={feature_dim}")
        data = data.reshape(-1, feature_dim).astype(np.float32)
        xyz = data[:, :3]
        label_column = source.get("label_column")
        labels = data[:, int(label_column)] if label_column is not None else None
        feature_columns = source.get("feature_columns")
        if feature_columns is None:
            excluded = {0, 1, 2}
            if label_column is not None:
                excluded.add(int(label_column))
            feature_columns = [i for i in range(feature_dim) if i not in excluded]
        features = data[:, feature_columns].astype(np.float32) if feature_columns else None
        feature_names = [f"f{idx}" for idx in feature_columns]
        return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=feature_names, source_path=path)

    if suffix == ".npz":
        with np.load(path) as data:
            xyz = data["xyz"] if "xyz" in data else data["points"]
            features = data["features"] if "features" in data else None
            labels = data["labels"] if "labels" in data else None
            feature_names = [str(v) for v in data["feature_names"]] if "feature_names" in data else []
        return PointCloud(
            xyz=xyz.astype(np.float32),
            features=features.astype(np.float32) if features is not None else None,
            labels=labels,
            feature_names=feature_names,
            source_path=path,
        )

    if suffix in {".csv", ".txt"}:
        delimiter = "," if suffix == ".csv" else None
        data = np.loadtxt(path, delimiter=delimiter, skiprows=int(source.get("skiprows", 0))).astype(np.float32)
        x_col, y_col, z_col = source.get("xyz_columns", [0, 1, 2])
        xyz = data[:, [x_col, y_col, z_col]]
        label_column = source.get("label_column")
        labels = data[:, int(label_column)] if label_column is not None else None
        feature_columns = source.get("feature_columns", [])
        features = data[:, feature_columns].astype(np.float32) if feature_columns else None
        feature_names = [f"f{idx}" for idx in feature_columns]
        return PointCloud(xyz=xyz, features=features, labels=labels, feature_names=feature_names, source_path=path)

    raise ValueError(f"Unsupported point cloud format: {path}")


def sample_pcd_field(path: str | Path, field: str, step: int = 10000) -> np.ndarray:
    path = project_path(path)
    header = read_pcd_header(path)
    if header.data != "binary":
        records, _header = read_pcd(path)
        return _field_array(records, field)[::step]
    dtype = _pcd_dtype(header)
    if field not in (dtype.names or ()):
        raise KeyError(f"Field '{field}' is not available. Available fields: {', '.join(dtype.names or ())}")
    values: list[Any] = []
    with path.open("rb") as f:
        for index in range(0, header.points, step):
            f.seek(header.data_offset + index * dtype.itemsize)
            row = np.fromfile(f, dtype=dtype, count=1)
            values.append(row[field][0])
    return np.asarray(values)


def palette(num_classes: int) -> np.ndarray:
    base = np.array(
        [
            [88, 88, 88],
            [230, 86, 70],
            [70, 150, 230],
            [80, 190, 120],
            [230, 180, 60],
            [165, 110, 215],
            [60, 190, 190],
            [230, 120, 180],
        ],
        dtype=np.uint8,
    )
    if num_classes <= len(base):
        return base[:num_classes]
    rng = np.random.default_rng(13)
    extra = rng.integers(30, 240, size=(num_classes - len(base), 3), dtype=np.uint8)
    return np.vstack([base, extra])


def write_label_ply(path: str | Path, xyz: np.ndarray, labels: np.ndarray, colors: np.ndarray | None = None) -> None:
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    labels = np.asarray(labels)
    if colors is None:
        colors = palette(int(labels.max()) + 1 if labels.size else 1)[labels.astype(int)]
    colors = np.asarray(colors, dtype=np.uint8)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property int label\n")
        f.write("end_header\n")
        for point, color, label in zip(xyz, colors, labels):
            f.write(
                f"{point[0]:.5f} {point[1]:.5f} {point[2]:.5f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])} {int(label)}\n"
            )
