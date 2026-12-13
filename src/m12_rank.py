import torch
from torch import nn


EMBEDDING_FIELDS = (
    "emb_anchor",
    "emb_recent_four",
    "emb_old_interest",
    "emb_favorite",
    "emb_last_event",
    "emb_max_recent",
    "emb_mean_recent",
    "emb_candidate_token",
    "emb_anchor_token",
    "emb_recent_token_share",
    "emb_recent_history_count",
)


def expand(model, new_width):
    old = model.numeric[0]
    original = (old.in_features - 3) // 2
    if new_width < original:
        raise ValueError("the new schema must preserve every existing feature")
    layer = nn.Linear(
        2 * new_width + 3,
        old.out_features,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :original].copy_(old.weight[:, :original])
        layer.weight[:, new_width : new_width + original].copy_(
            old.weight[:, original : 2 * original]
        )
        layer.weight[:, -3:].copy_(old.weight[:, -3:])
        layer.bias.copy_(old.bias)
    model.numeric[0] = layer
    return model
