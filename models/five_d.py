"""Longitudinal fMRI CrossFormer. Input axes are batch, visit, frame, H, W, D."""

from math import prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CrossScaleEmbedding(nn.Module):
    """Apply each spatial branch to every (visit, frame) with the same filters."""

    def __init__(self, inputs, width, kernels, stride):
        super().__init__()
        if not kernels or width % (2 ** (len(kernels) - 1)):
            raise ValueError("Channel count must accommodate all convolution branches")
        self.branches = nn.ModuleList()
        for i, k in enumerate(kernels):
            if k < stride or (k - stride) % 2:
                raise ValueError("Kernel and stride must allow symmetric padding")
            out = width // 2 ** min(i + 1, len(kernels) - 1)
            self.branches.append(nn.Conv3d(inputs, out, k, stride, (k - stride) // 2))

    def forward(self, x):
        b, p, t = x.shape[:3]
        volumes = x.flatten(0, 2).movedim(-1, 1)
        y = torch.cat([branch(volumes) for branch in self.branches], dim=1)
        return y.movedim(1, -1).unflatten(0, (b, p, t))


class TokenGroups(nn.Module):
    """Partition a grid once. SDA uses interval 1, LDA groups by stride residue."""

    def __init__(self, shape, window, interval=1):
        super().__init__()
        if len(window) != len(shape) or min(*window, interval) < 1:
            raise ValueError("Invalid attention window or interval")
        # Cartesian product of axis groups. -1 marks padding in edge windows.
        index = torch.zeros(1, 1, dtype=torch.long)
        for n, side in zip(shape, window):
            step = min(n, interval)
            limit = min(side, (n + step - 1) // step)
            rows = []
            for offset in range(step):
                axis = torch.arange(offset, n, step)
                for chunk in axis.split(limit):
                    rows.append(F.pad(chunk, (0, limit - len(chunk)), value=-1))
            axis = torch.stack(rows)
            previous = index[:, None, :, None]
            current = axis[None, :, None, :]
            flat = torch.where(
                (previous >= 0) & (current >= 0), previous * n + current, -1
            )
            index = flat.reshape(-1, index.size(1) * limit)
        # A single gather reconstructs grid order, excluding all padded queries.
        restore = torch.empty(prod(shape), dtype=torch.long)
        keep = index.flatten() >= 0
        restore[index.flatten()[keep]] = torch.arange(index.numel())[keep]
        self.register_buffer("restore", restore, persistent=False)
        self.register_buffer("valid", index >= 0, persistent=False)
        self.register_buffer("index", index.clamp_min(0), persistent=False)

    def attend(self, x, qkv, heads):
        b, c = x.size(0), x.size(-1)
        tokens = x.reshape(b, -1, c)
        length = self.index.size(1)
        # Limit simultaneous windows for large 4D groups.
        chunk = max(1, 4_000_000 // (b * heads * length * length))
        outputs = []
        for ids, valid in zip(self.index.split(chunk), self.valid.split(chunk)):
            windows = tokens[:, ids]
            q, k, v = (
                qkv(windows)
                .reshape(-1, length, 3, heads, c // heads)
                .permute(2, 0, 3, 1, 4)
            )
            mask = valid.repeat(b, 1)[:, None, None, :]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            outputs.append(y.transpose(1, 2).reshape(b, -1, c))
        return torch.cat(outputs, dim=1).index_select(1, self.restore).reshape_as(x)


class AttentionBlock(nn.Module):
    def __init__(self, shape, width, heads, hidden):
        super().__init__()
        if width % heads:
            raise ValueError("Heads must evenly divide the embedding width")
        self.heads = heads
        if len(shape) == 4:
            t, h, w, d = shape
            self.spatial = nn.Parameter(torch.empty(1, h, w, d, width))
            self.frame = nn.Parameter(torch.empty(t, 1, 1, 1, width))
            nn.init.normal_(self.spatial, std=0.02)
            nn.init.normal_(self.frame, std=0.02)
        else:
            self.visit = nn.Parameter(torch.empty(shape[0], 1, 1, 1, 1, width))
            nn.init.normal_(self.visit, std=0.02)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def forward(self, x, grouping):
        pos = self.visit if hasattr(self, "visit") else self.spatial + self.frame
        y = grouping.attend(self.norm1(x) + pos, self.qkv, self.heads)
        x = x + self.proj(y)
        return x + self.mlp(self.norm2(x))


class Stage(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        c = cfg["width"] * (2**i)
        grid = cfg["size"] // (4 * 2**i)
        shape = (cfg["frames"], grid, grid, grid)
        p = cfg["positions"]
        heads = cfg["heads"][i]
        self.embed = (
            CrossScaleEmbedding(1, c, cfg["kernels"], 4)
            if i == 0
            else CrossScaleEmbedding(c // 2, c, [2, 4], 2)
        )
        window = [cfg["groups"][i]] * 4
        self.local = TokenGroups(shape, window)
        self.distant = TokenGroups(shape, window, cfg["intervals"][i])
        self.blocks = nn.ModuleList(
            [
                AttentionBlock(shape, c, heads, cfg["mlp_ratio"] * c)
                for _ in range(2 * cfg["pairs"][i])
            ]
        )
        self.conv = nn.Conv3d(c, c, 3, padding=1)
        self.cross_visit = TokenGroups((p, *shape), cfg["period_window"])
        # Reference choice for the P-dependent projections in the PCB.
        self.period = AttentionBlock((p, *shape), c, heads, p * c)
        self.skip = nn.LayerNorm(c) if cfg["skip"] else None
        self.checkpoint_blocks = cfg["checkpoint_blocks"]

    def apply_block(self, block, x, grouping):
        if self.checkpoint_blocks and self.training:
            return checkpoint(block, x, grouping, use_reentrant=False)
        return block(x, grouping)

    def forward(self, x):
        embedding = self.embed(x)
        b, p, t = embedding.shape[:3]
        # Merge positions with the batch only for the shared within-scan encoder.
        x = embedding.flatten(0, 1)
        for j, block in enumerate(self.blocks):
            x = self.apply_block(block, x, self.distant if j % 2 else self.local)
        x = self.conv(x.flatten(0, 1).movedim(-1, 1))
        x = x.movedim(1, -1).unflatten(0, (b, p, t))
        x = self.apply_block(self.period, x, self.cross_visit)
        return self.skip(x + embedding) if self.skip is not None else x


class FiveDfCF(nn.Module):
    """One pair of logits per subsequence. Aggregate logits separately for inference."""

    def __init__(self, cfg):
        super().__init__()
        depth = len(cfg["pairs"])
        if not depth or any(
            len(cfg[key]) != depth for key in ("heads", "groups", "intervals")
        ):
            raise ValueError("Expected one head, group and interval setting per stage")
        if cfg["size"] % (4 * 2 ** (depth - 1)):
            raise ValueError("Spatial size must be divisible by the cumulative stride")
        self.input_shape = (cfg["positions"], cfg["frames"], *[cfg["size"]] * 3)
        if (
            min(
                *self.input_shape,
                cfg["width"],
                cfg["subsequences"],
                *cfg["heads"],
                *cfg["pairs"],
            )
            <= 0
        ):
            raise ValueError("All dimensions and depths must be positive")
        self.stages = nn.Sequential(*(Stage(cfg, i) for i in range(depth)))
        self.classifier = nn.Linear(cfg["width"] * 2 ** (depth - 1), 2)

    def forward(self, x):
        if tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(
                f"Expected [B, {self.input_shape}], received {tuple(x.shape)}"
            )
        x = self.stages(x.unsqueeze(-1))
        return self.classifier(x.mean(dim=(1, 2, 3, 4, 5)))


class LoRALinear(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def add_lora(model, rank):
    """Call on a CPU backbone after loading its trained weights."""
    if rank < 1:
        raise ValueError("LoRA rank must be positive")
    model.requires_grad_(False)
    for module in list(model.modules()):
        if isinstance(module, AttentionBlock):
            module.qkv = LoRALinear(module.qkv, rank)
    model.classifier.requires_grad_(True)
    return model
