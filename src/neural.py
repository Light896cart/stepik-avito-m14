import torch
from torch import nn
from torch.nn import functional as F


DIM = 64

CONTEXT = 4

ITEM_BUCKETS = (2_048, 512, 8_192)

FIELDS = ("token", "cat", "region", "place")


class SequenceTower(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.item_id = nn.Embedding(vocabulary + 1, DIM, padding_idx=0)
        self.category = nn.Embedding(ITEM_BUCKETS[0], DIM)
        self.region = nn.Embedding(ITEM_BUCKETS[1], DIM)
        self.location = nn.Embedding(ITEM_BUCKETS[2], DIM)
        self.item_net = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM))
        self.event = nn.Embedding(4, DIM, padding_idx=0)
        self.recency = nn.Embedding(9, DIM)
        self.sequence = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM), nn.GELU())
        self.query = nn.Sequential(
            nn.Linear(2 * DIM, 128), nn.GELU(), nn.Linear(128, DIM)
        )

    def item(self, keys):
        token, category, region, location = keys.unbind(dim=-1)
        values = self.item_id(token) + 0.6 * self.category(category)
        values = values + 0.35 * self.region(region) + 0.3 * self.location(location)
        return F.normalize(self.item_net(values).float(), dim=-1)

    def context(self, keys, types, gaps):
        content = self.item(keys)
        weights = (1.0 + 0.5 * (types - 1).clamp(min=0)) / (1.0 + gaps.float())
        weights = weights * (types > 0)
        encoded = self.sequence(content + self.event(types) + self.recency(gaps))
        result = (encoded * weights[..., None]).sum(dim=-2) / weights.sum(
            -1, keepdim=True
        ).clamp(min=1)
        return F.normalize(result.float(), dim=-1)

    def forward(self, anchor, context, types, gaps, mode="both"):
        a = self.item(anchor)
        h = self.context(context, types, gaps)
        if mode == "anchor":
            h = torch.zeros_like(h)
        elif mode == "history":
            a = torch.zeros_like(a)
        return F.normalize(self.query(torch.cat([a, h], dim=-1)).float(), dim=-1)


def ids_sql(alias):
    return ", ".join(
        f"(hash(coalesce({alias}.{name},0)) % {b})::INT AS {field}"
        for name, b, field in zip(
            ("microcat_id", "region_id", "location_id"), ITEM_BUCKETS, FIELDS[1:]
        )
    )


def event_code(column):
    return f"CASE {column} WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END"


def load_model(path, device):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = SequenceTower(bundle["vocabulary"]).to(device)
    model.load_state_dict(bundle["state"])
    return model.eval(), bundle
