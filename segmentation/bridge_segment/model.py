from __future__ import annotations

import torch
from torch import nn


def _knn_indices(source: torch.Tensor, k: int) -> torch.Tensor:
    batch_size, num_points, _channels = source.shape
    if num_points < 2:
        raise ValueError("At least two points are required for neighborhood models.")
    neighbors = min(k, num_points - 1)
    with torch.no_grad():
        distances = torch.cdist(source.float(), source.float())
        return distances.topk(k=neighbors + 1, dim=-1, largest=False).indices[:, :, 1:]


def _gather_neighbors(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch_size, num_points, channels = x.shape
    _batch_idx, query_points, neighbors = indices.shape
    base = torch.arange(batch_size, device=x.device).view(batch_size, 1, 1) * num_points
    flat_indices = (indices + base).reshape(-1)
    flat = x.reshape(batch_size * num_points, channels)
    return flat[flat_indices].reshape(batch_size, query_points, neighbors, channels)


def _gather_points(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch_size, num_points, channels = x.shape
    if indices.dim() == 3:
        return _gather_neighbors(x, indices)
    base = torch.arange(batch_size, device=x.device).view(batch_size, 1) * num_points
    flat_indices = (indices + base).reshape(-1)
    flat = x.reshape(batch_size * num_points, channels)
    return flat[flat_indices].reshape(batch_size, indices.shape[1], channels)


def _sample_indices(num_points: int, sample_count: int, device: torch.device) -> torch.Tensor:
    if sample_count >= num_points:
        return torch.arange(num_points, device=device, dtype=torch.long)
    return torch.linspace(0, num_points - 1, sample_count, device=device).long()


def _three_nn_interpolate(
    target_coords: torch.Tensor,
    source_coords: torch.Tensor,
    source_features: torch.Tensor,
) -> torch.Tensor:
    neighbors = min(3, source_coords.shape[1])
    distances = torch.cdist(target_coords.float(), source_coords.float())
    dist, indices = distances.topk(k=neighbors, dim=-1, largest=False)
    weights = 1.0 / torch.clamp(dist, min=1e-8)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    source_points = source_features.transpose(1, 2).contiguous()
    gathered = _gather_points(source_points, indices)
    interpolated = (gathered * weights.unsqueeze(-1)).sum(dim=2)
    return interpolated.transpose(1, 2).contiguous()


class PointNetSeg(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        self.local = nn.Sequential(
            nn.Conv1d(input_channels, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.global_encoder = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(64 + 256, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # Input shape: [batch, num_points, input_channels].
        x = points.transpose(1, 2).contiguous()
        local_features = self.local(x)
        encoded = self.global_encoder(local_features)
        global_features = torch.max(encoded, dim=2, keepdim=True).values
        global_features = global_features.expand(-1, -1, local_features.shape[2])
        logits = self.head(torch.cat([local_features, global_features], dim=1))
        return logits


class PointNetWideSeg(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        self.local = nn.Sequential(
            nn.Conv1d(input_channels, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.global_encoder = nn.Sequential(
            nn.Conv1d(128, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(128 + 512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = points.transpose(1, 2).contiguous()
        local_features = self.local(x)
        encoded = self.global_encoder(local_features)
        global_features = torch.max(encoded, dim=2, keepdim=True).values
        global_features = global_features.expand(-1, -1, local_features.shape[2])
        return self.head(torch.cat([local_features, global_features], dim=1))


class ResidualPointBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.block(x) + self.shortcut(x))


class PointNextLiteSeg(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.encoder = nn.Sequential(
            ResidualPointBlock(64, 64, dropout=dropout * 0.25),
            ResidualPointBlock(64, 128, dropout=dropout * 0.25),
            ResidualPointBlock(128, 128, dropout=dropout * 0.5),
            ResidualPointBlock(128, 256, dropout=dropout * 0.5),
            ResidualPointBlock(256, 256, dropout=dropout * 0.5),
        )
        self.global_encoder = nn.Sequential(
            nn.Conv1d(256, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(256 + 512, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = points.transpose(1, 2).contiguous()
        local_features = self.encoder(self.stem(x))
        encoded = self.global_encoder(local_features)
        global_features = torch.max(encoded, dim=2, keepdim=True).values
        global_features = global_features.expand(-1, -1, local_features.shape[2])
        return self.head(torch.cat([local_features, global_features], dim=1))


class EdgeConvLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, channels, points].
        x_points = x.transpose(1, 2).contiguous()
        neighbors = _gather_neighbors(x_points, indices)
        central = x_points.unsqueeze(2).expand_as(neighbors)
        edge_features = torch.cat([neighbors - central, central], dim=3)
        edge_features = edge_features.permute(0, 3, 1, 2).contiguous()
        return self.mlp(edge_features).max(dim=-1).values


class EdgeConvSeg(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        k: int = 16,
        emb_dims: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.k = k

        self.edge1 = EdgeConvLayer(input_channels, 64)
        self.edge2 = EdgeConvLayer(64, 64)
        self.edge3 = EdgeConvLayer(64, 128)
        self.edge4 = EdgeConvLayer(128, 256)
        self.global_encoder = nn.Sequential(
            nn.Conv1d(64 + 64 + 128 + 256, emb_dims, 1, bias=False),
            nn.BatchNorm1d(emb_dims),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(64 + 64 + 128 + 256 + emb_dims, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        coords = points[:, :, :3].contiguous()
        indices = _knn_indices(coords, self.k)
        x0 = points.transpose(1, 2).contiguous()
        x1 = self.edge1(x0, indices)
        x2 = self.edge2(x1, indices)
        x3 = self.edge3(x2, indices)
        x4 = self.edge4(x3, indices)
        local_features = torch.cat([x1, x2, x3, x4], dim=1)
        encoded = self.global_encoder(local_features)
        global_features = torch.max(encoded, dim=2, keepdim=True).values
        global_features = global_features.expand(-1, -1, points.shape[1])
        return self.head(torch.cat([local_features, global_features], dim=1))


class PointTransformerBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)
        self.value = nn.Linear(channels, channels, bias=False)
        self.position = nn.Sequential(
            nn.Linear(3, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
        )
        self.attention = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, 1),
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, coords: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        query = self.query(y)
        key = self.key(y)
        value = self.value(y)
        neighbor_key = _gather_neighbors(key, indices)
        neighbor_value = _gather_neighbors(value, indices)
        neighbor_coords = _gather_neighbors(coords, indices)
        relative_position = coords.unsqueeze(2) - neighbor_coords
        position = self.position(relative_position)
        attention = self.attention(query.unsqueeze(2) - neighbor_key + position)
        attention = torch.softmax(attention, dim=2)
        y = (attention * (neighbor_value + position)).sum(dim=2)
        x = x + self.dropout(y)
        return x + self.ffn(self.norm2(x))


class PointTransformerLiteSeg(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        k: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.k = k

        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.block1 = PointTransformerBlock(64, dropout=dropout)
        self.project2 = nn.Sequential(
            nn.Conv1d(64, 96, 1, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
        )
        self.block2 = PointTransformerBlock(96, dropout=dropout)
        self.project3 = nn.Sequential(
            nn.Conv1d(96, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.block3 = PointTransformerBlock(128, dropout=dropout)
        self.global_encoder = nn.Sequential(
            nn.Conv1d(64 + 96 + 128, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(64 + 96 + 128 + 512, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        coords = points[:, :, :3].contiguous()
        indices = _knn_indices(coords, self.k)
        x1 = self.stem(points.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        x1 = self.block1(x1, coords, indices)
        x2 = self.project2(x1.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        x2 = self.block2(x2, coords, indices)
        x3 = self.project3(x2.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        x3 = self.block3(x3, coords, indices)
        local_features = torch.cat(
            [
                x1.transpose(1, 2).contiguous(),
                x2.transpose(1, 2).contiguous(),
                x3.transpose(1, 2).contiguous(),
            ],
            dim=1,
        )
        encoded = self.global_encoder(local_features)
        global_features = torch.max(encoded, dim=2, keepdim=True).values
        global_features = global_features.expand(-1, -1, points.shape[1])
        return self.head(torch.cat([local_features, global_features], dim=1))


class PointNet2SetAbstraction(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sample_count: int, k: int) -> None:
        super().__init__()
        self.sample_count = sample_count
        self.k = k
        mid_channels = max(out_channels // 2, 32)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels + 3, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, coords: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_points, _ = coords.shape
        sampled = _sample_indices(num_points, self.sample_count, coords.device)
        sampled = sampled.unsqueeze(0).expand(batch_size, -1)
        center_coords = _gather_points(coords, sampled)
        neighbors = min(self.k, num_points)
        distances = torch.cdist(center_coords.float(), coords.float())
        indices = distances.topk(k=neighbors, dim=-1, largest=False).indices
        grouped_coords = _gather_points(coords, indices)
        grouped_features = _gather_points(features.transpose(1, 2).contiguous(), indices)
        relative_coords = grouped_coords - center_coords.unsqueeze(2)
        grouped = torch.cat([relative_coords, grouped_features], dim=-1)
        grouped = grouped.permute(0, 3, 1, 2).contiguous()
        new_features = self.mlp(grouped).max(dim=-1).values
        return center_coords, new_features


class FeaturePropagation(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        target_coords: torch.Tensor,
        source_coords: torch.Tensor,
        target_features: torch.Tensor,
        source_features: torch.Tensor,
    ) -> torch.Tensor:
        interpolated = _three_nn_interpolate(target_coords, source_coords, source_features)
        return self.mlp(torch.cat([target_features, interpolated], dim=1))


class PointNet2LiteSeg(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        sample_counts: tuple[int, int, int] = (1024, 256, 64),
        k: int = 24,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.sa1 = PointNet2SetAbstraction(input_channels, 64, sample_counts[0], k)
        self.sa2 = PointNet2SetAbstraction(64, 128, sample_counts[1], k)
        self.sa3 = PointNet2SetAbstraction(128, 256, sample_counts[2], k)
        self.fp3 = FeaturePropagation(128 + 256, 128, dropout=dropout * 0.25)
        self.fp2 = FeaturePropagation(64 + 128, 96, dropout=dropout * 0.25)
        self.fp1 = FeaturePropagation(input_channels + 96, 128, dropout=dropout * 0.5)
        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        coords0 = points[:, :, :3].contiguous()
        features0 = points.transpose(1, 2).contiguous()
        coords1, features1 = self.sa1(coords0, features0)
        coords2, features2 = self.sa2(coords1, features1)
        coords3, features3 = self.sa3(coords2, features2)
        up2 = self.fp3(coords2, coords3, features2, features3)
        up1 = self.fp2(coords1, coords2, features1, up2)
        up0 = self.fp1(coords0, coords1, features0, up1)
        return self.head(up0)


class PointMLPLocalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sample_count: int, k: int, dropout: float) -> None:
        super().__init__()
        self.sample_count = sample_count
        self.k = k
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels + 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, coords: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_points, _ = coords.shape
        sampled = _sample_indices(num_points, self.sample_count, coords.device)
        sampled = sampled.unsqueeze(0).expand(batch_size, -1)
        center_coords = _gather_points(coords, sampled)
        distances = torch.cdist(center_coords.float(), coords.float())
        indices = distances.topk(k=min(self.k, num_points), dim=-1, largest=False).indices
        grouped_coords = _gather_points(coords, indices)
        grouped_features = _gather_points(features.transpose(1, 2).contiguous(), indices)
        relative_coords = grouped_coords - center_coords.unsqueeze(2)
        grouped = torch.cat([relative_coords, grouped_features], dim=-1)
        grouped = grouped.permute(0, 3, 1, 2).contiguous()
        x = self.pre(grouped)
        x = self.activation(x + self.residual(x))
        return center_coords, x.max(dim=-1).values


class PointMLPLiteSeg(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        sample_counts: tuple[int, int, int] = (1024, 256, 64),
        k: int = 24,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.block1 = PointMLPLocalBlock(input_channels, 96, sample_counts[0], k, dropout=dropout * 0.25)
        self.block2 = PointMLPLocalBlock(96, 160, sample_counts[1], k, dropout=dropout * 0.25)
        self.block3 = PointMLPLocalBlock(160, 256, sample_counts[2], k, dropout=dropout * 0.5)
        self.fp3 = FeaturePropagation(160 + 256, 160, dropout=dropout * 0.25)
        self.fp2 = FeaturePropagation(96 + 160, 128, dropout=dropout * 0.25)
        self.fp1 = FeaturePropagation(input_channels + 128, 160, dropout=dropout * 0.5)
        self.head = nn.Sequential(
            nn.Conv1d(160, 160, 1, bias=False),
            nn.BatchNorm1d(160),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(160, 96, 1, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(96, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        coords0 = points[:, :, :3].contiguous()
        features0 = points.transpose(1, 2).contiguous()
        coords1, features1 = self.block1(coords0, features0)
        coords2, features2 = self.block2(coords1, features1)
        coords3, features3 = self.block3(coords2, features2)
        up2 = self.fp3(coords2, coords3, features2, features3)
        up1 = self.fp2(coords1, coords2, features1, up2)
        up0 = self.fp1(coords0, coords1, features0, up1)
        return self.head(up0)


def build_model(model_config: dict | None, input_channels: int, num_classes: int) -> nn.Module:
    model_config = dict(model_config or {})
    name = str(model_config.get("name", "pointnet")).lower()
    dropout = float(model_config.get("dropout", 0.3))
    if name == "pointnet":
        return PointNetSeg(input_channels=input_channels, num_classes=num_classes, dropout=dropout)
    if name == "pointnet_wide":
        return PointNetWideSeg(input_channels=input_channels, num_classes=num_classes, dropout=dropout)
    if name in {"pointnext_lite", "residual_mlp"}:
        return PointNextLiteSeg(input_channels=input_channels, num_classes=num_classes, dropout=dropout)
    if name in {"edgeconv", "dgcnn_lite"}:
        return EdgeConvSeg(
            input_channels=input_channels,
            num_classes=num_classes,
            k=int(model_config.get("k", 16)),
            emb_dims=int(model_config.get("emb_dims", 512)),
            dropout=dropout,
        )
    if name in {"point_transformer_lite", "pointtransformer_lite"}:
        return PointTransformerLiteSeg(
            input_channels=input_channels,
            num_classes=num_classes,
            k=int(model_config.get("k", 16)),
            dropout=dropout,
        )
    if name in {"pointnet2_lite", "pointnet++", "pointnet2"}:
        samples = tuple(int(value) for value in model_config.get("sample_counts", [1024, 256, 64]))
        if len(samples) != 3:
            raise ValueError("pointnet2_lite sample_counts must have exactly three values.")
        return PointNet2LiteSeg(
            input_channels=input_channels,
            num_classes=num_classes,
            sample_counts=samples,
            k=int(model_config.get("k", 24)),
            dropout=dropout,
        )
    if name in {"pointmlp_lite", "pointmlp"}:
        samples = tuple(int(value) for value in model_config.get("sample_counts", [1024, 256, 64]))
        if len(samples) != 3:
            raise ValueError("pointmlp_lite sample_counts must have exactly three values.")
        return PointMLPLiteSeg(
            input_channels=input_channels,
            num_classes=num_classes,
            sample_counts=samples,
            k=int(model_config.get("k", 24)),
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model name: {name}")
