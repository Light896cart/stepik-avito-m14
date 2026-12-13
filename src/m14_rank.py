import json
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from m11_rank import Attention, EncoderLayer, Pack, Ranker
from m12_rank import EMBEDDING_FIELDS, expand
from neural import DIM, ITEM_BUCKETS
from retrieval import FEATURES


DROP = {
    "pair_c_1h",
    "pair_c_6h",
    "pair_c_24h",
    "pair_c_72h",
    "pair_c_168h",
}

WIDTH = 256

TOP = 32


class Metadata(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(count, DIM, padding_idx=0) for count in ITEM_BUCKETS
        )

    def forward(self, keys):
        return torch.stack(
            [e(keys[..., i + 1]) for i, e in enumerate(self.embeddings)]
        ).mean(0)


class FullPack(Pack):
    def __init__(self, path):
        super().__init__(path / "pack")
        feature_path = path / "extra"
        report = json.loads((feature_path / "ready.json").read_text())
        self.extra = np.load(feature_path / "extra.npy", mmap_mode="r")
        self.columns = [
            i for i, name in enumerate(report["fields"]) if name not in DROP
        ]
        self.fields = (
            *FEATURES,
            "neural_score",
            *(report["fields"][i] for i in self.columns),
            *EMBEDDING_FIELDS,
        )
        self.lengths = self.valid.sum(1)
        if self.extra.shape[:2] != self.ids.shape or report["day"] != self.info["day"]:
            raise ValueError(f"{path}: feature and candidate pack mismatch")

    def batch(self, rows, take=None):
        take = take or max(16, 16 * ((int(self.lengths[rows].max()) + 15) // 16))
        history, anchor, items, numeric, valid = super().batch(rows, take)
        extra = torch.as_tensor(self.extra[rows, :take], device="cuda")
        return (
            history,
            anchor,
            items,
            torch.cat((numeric, extra[..., self.columns]), -1),
            valid,
        )


class Universal(Ranker):
    def __init__(self, tower, fields):
        super().__init__(tower or nn.Identity(), WIDTH, False)
        self.has_tower = tower is not None
        self.metadata = Metadata()
        self.compare = Attention(WIDTH)
        self.compare_norm = nn.LayerNorm(WIDTH)
        self.compare_feed = EncoderLayer(WIDTH).ff
        expand(self, len(fields))
        nn.init.xavier_uniform_(self.numeric[0].weight)

    def item_vectors(self, keys):
        if self.has_tower:
            with torch.set_grad_enabled(
                torch.is_grad_enabled()
                and getattr(self.tower, "train_new_items", False)
            ):
                frozen = self.tower.item(keys)
            return frozen + 0.15 * self.metadata(keys), frozen
        fallback = self.metadata(keys)
        return fallback, F.normalize(fallback.float(), dim=-1)

    def forward(self, history, anchors, candidates, numeric, valid):
        state = self.represent(history, anchors, candidates, numeric, valid)
        return self.head(state).squeeze(-1).float()

    def represent(self, history, anchors, candidates, numeric, valid):
        kind, gap = history[..., 4], history[..., 5]
        anchor, a = self.item_vectors(anchors)
        items, c = self.item_vectors(candidates)
        past, h = self.item_vectors(history[..., :4])
        keep = kind > 0
        recent = h[:, :16]
        recent_keep = keep[:, :16]
        if self.has_tower:
            with torch.no_grad():
                interest = self.tower.context(
                    history[:, :4, :4], kind[:, :4], gap[:, :4]
                )
                query = F.normalize(
                    self.tower.query(torch.cat((a, interest), -1)).float(), dim=-1
                )
        else:
            interest = F.normalize((h[:, :4] * keep[:, :4, None]).sum(1), dim=-1)
            query = F.normalize(a + interest, dim=-1)
        older = F.normalize((h * (keep & gap.ge(4))[..., None]).sum(1), dim=-1)
        favorite = F.normalize((h * kind.eq(2)[..., None]).sum(1), dim=-1)
        scores = torch.stack(
            [(c * x[:, None]).sum(-1) for x in (a, interest, older, favorite, h[:, 0])],
            -1,
        )
        similarity = (c @ recent.transpose(1, 2)).float()
        recent_max = torch.where(
            recent_keep.any(1)[:, None],
            similarity.masked_fill(~recent_keep[:, None], -2).amax(-1),
            0,
        )
        recent_mean = (similarity * recent_keep[:, None]).sum(-1) / recent_keep.sum(
            1
        ).clamp_min(1)[:, None]
        count = recent_keep.sum(1)
        token = candidates[..., 0].gt(0) & self.has_tower
        compact = torch.stack(
            (
                recent_max,
                recent_mean,
                token.float(),
                (anchors[:, 0].gt(0) & self.has_tower)
                .float()[:, None]
                .expand_as(recent_max),
                (
                    (history[:, :16, 0].gt(0) & recent_keep).sum(1).float()
                    * self.has_tower
                    / count.clamp_min(1)
                )[:, None].expand_as(recent_max),
                (keep.sum(1).log1p() / 5)[:, None].expand_as(recent_max),
            ),
            -1,
        )
        numeric = torch.cat((numeric, scores, compact), -1)
        present = numeric.isfinite()
        numeric = torch.where(present, numeric, 0).clamp(-24, 24) / 4
        bridge = torch.stack(
            (
                (c * a[:, None]).sum(-1),
                (c * interest[:, None]).sum(-1),
                (c * query[:, None]).sum(-1),
            ),
            -1,
        )
        tabular = self.numeric(
            torch.cat((numeric, present.to(numeric.dtype), bridge), -1)
        )
        q = self.item(items)
        states = self.item(past) + self.event(kind) + self.gap(gap)
        states = torch.cat((self.item(anchor)[:, None], states), 1)
        states = states + self.position(
            torch.arange(states.size(1), device=states.device)
        )
        history_keep = F.pad(keep, (1, 0), value=True)
        for layer in self.layers:
            states = layer(states, history_keep)
        context = self.cross(q, self.history_norm(states), history_keep)
        x = self.compare_norm(q + context + tabular)
        shortlist = valid[:, :TOP].clone()
        shortlist[:, 0] = True
        q = q + self.compare(x, x[:, :TOP], shortlist)
        q = q + self.compare_feed(q)
        x0 = torch.cat((q, tabular), -1)
        crossed = x0
        for layer in self.interaction:
            crossed = crossed + x0 * layer(crossed)
        mix = self.gate(torch.cat((q, tabular, context), -1)).sigmoid()
        fused = context + mix * (tabular - context)
        residual = self.input(torch.cat((crossed, fused, q), -1))
        return residual + self.residual(residual)


def infer(model, pack, until, batch):
    scores = np.full(pack.ids.shape, -np.inf, dtype=np.float32)
    model.eval()
    order = np.argsort(pack.lengths, kind="stable")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(order), batch):
            if perf_counter() >= until:
                raise TimeoutError("prediction deadline")
            rows = order[start : start + batch]
            inputs = pack.batch(rows)
            values = model(*inputs).masked_fill(~inputs[-1], -torch.inf)
            scores[rows, : values.shape[1]] = values.cpu().numpy()
    return scores
