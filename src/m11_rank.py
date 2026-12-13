import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import DIM
from retrieval import FEATURES


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, query, context, keep):
        batch, size, width = query.shape
        q = self.q(query).reshape(batch, size, 4, width // 4).transpose(1, 2)
        k, v = self.kv(context).reshape(batch, -1, 2, 4, width // 4).unbind(2)
        values = F.scaled_dot_product_attention(
            q,
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=keep[:, None, None, :],
            dropout_p=0.05 if self.training else 0.0,
        )
        return self.out(values.transpose(1, 2).reshape(batch, size, width))


class EncoderLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = Attention(width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(2 * width, width),
        )

    def forward(self, x, keep):
        norm = self.norm(x)
        x = x + self.attention(norm, norm, keep)
        return x + self.ff(x)


class Ranker(nn.Module):
    def __init__(self, tower, width, candidate_attention):
        super().__init__()
        self.tower = tower.requires_grad_(False)
        self.item = nn.Linear(DIM, width)
        self.event = nn.Embedding(4, width)
        self.gap = nn.Embedding(9, width)
        self.position = nn.Embedding(129, width)
        self.layers = nn.ModuleList(EncoderLayer(width) for _ in range(3))
        self.history_norm = nn.LayerNorm(width)
        self.cross = Attention(width)
        self.candidate_attention = EncoderLayer(width) if candidate_attention else None
        numeric_width = 2 * (len(FEATURES) + 1) + 3
        self.numeric = nn.Sequential(
            nn.Linear(numeric_width, width), nn.LayerNorm(width), nn.GELU()
        )
        self.interaction = nn.ModuleList(
            nn.Sequential(
                nn.Linear(2 * width, width, bias=False), nn.Linear(width, 2 * width)
            )
            for _ in range(2)
        )
        self.gate = nn.Linear(3 * width, width)
        self.input = nn.Linear(4 * width, 512)
        self.residual = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.1)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, history, anchors, candidates, numeric, valid):
        kind, gap = history[..., 4], history[..., 5]
        with torch.no_grad():
            anchor = self.tower.item(anchors)
            items = self.tower.item(candidates)
            past = self.tower.item(history[..., :4])
            short = history[:, :4]
            interest = self.tower.context(short[..., :4], short[..., 4], short[..., 5])
            query = F.normalize(
                self.tower.query(torch.cat((anchor, interest), dim=-1)).float(), dim=-1
            )
            similarities = torch.stack(
                [(items * x[:, None, :]).sum(-1) for x in (anchor, interest, query)],
                dim=-1,
            )
        present = numeric.isfinite()
        if self.training:
            missing = torch.rand_like(numeric[..., :1]) < 0.05
            present = present & ~missing
        numeric = torch.where(present, numeric, 0).clamp(-24, 24) / 4
        tabular = self.numeric(
            torch.cat((numeric, present.to(numeric.dtype), similarities), dim=-1)
        )
        q = self.item(items)
        states = self.item(past) + self.event(kind) + self.gap(gap)
        states = torch.cat((self.item(anchor)[:, None], states), dim=1)
        states = states + self.position(
            torch.arange(states.size(1), device=states.device)
        )
        history_keep = F.pad(kind > 0, (1, 0), value=True)
        for layer in self.layers:
            states = layer(states, history_keep)
        history_features = self.cross(q, self.history_norm(states), history_keep)
        if self.candidate_attention is not None:
            size = min(32, q.size(1))
            short_keep = valid[:, :size].clone()
            short_keep[:, 0] = True
            first = self.candidate_attention(q[:, :size], short_keep)
            q = torch.cat((first, q[:, size:]), dim=1)
        x0 = torch.cat((q, tabular), dim=-1)
        crossed = x0
        for layer in self.interaction:
            crossed = crossed + x0 * layer(crossed)
        mix = self.gate(torch.cat((q, tabular, history_features), dim=-1)).sigmoid()
        fused = history_features + mix * (tabular - history_features)
        residual = self.input(torch.cat((crossed, fused, q), dim=-1))
        return self.head(residual + self.residual(residual)).squeeze(-1).float()


class Pack:
    def __init__(self, path):
        self.path = path
        self.info = json.loads((path / "pack.json").read_text())["config"]
        keys = (
            "history",
            "anchors",
            "items",
            "numeric",
            "valid",
            "ids",
            "labels",
            "request_ids",
            "users",
        )
        if self.info["kind"] != "test":
            keys += ("relevant",)
        for name in keys:
            setattr(self, name, np.load(path / f"{name}.npy", mmap_mode="r"))

    def batch(self, rows, take=None):
        history = self.history[rows]
        size = max(8, int(np.ceil((history[..., 4] > 0).sum(axis=1).max() / 8)) * 8)
        data = (
            history[:, :size],
            self.anchors[rows],
            self.items[rows, :take],
            self.numeric[rows, :take],
            self.valid[rows, :take],
        )
        return tuple(torch.as_tensor(x, device="cuda") for x in data)
