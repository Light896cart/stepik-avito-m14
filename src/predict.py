import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from evaluation import save_table
from hybrid_rank import relation
from m11 import digest, record
from m11_bridge import HISTORY
from m11_bridge import prepare as bridge
from m12_features import prepare as temporal_features
from m14_data import graph_proposals
from m14_rank import FullPack, Universal
from m14_submit import score
from model import build, build_base_candidates
from neural import load_model
from pipeline import connect, load_inputs
from reproduce import SHARDS, reproduce
from retrieval import FEATURES, build_candidates, build_graph

POOL = 500
BASE_POOL = "popularity_score + neighbor_score + seen_score + favorite_score"


def checked_assets(data, models):
    protocol = json.loads((models / "protocol.json").read_text(encoding="utf-8"))
    for base, key in ((data, "data_sha256"), (models, "model_sha256")):
        for name, checksum in protocol[key].items():
            path = base / name
            if digest(path) != checksum:
                raise ValueError(f"unexpected SHA-256 for {path}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required to score model weights. CPU replay is available via reproduce.py."
        )
    state = torch.load(models / "ranker.pt", map_location="cpu", weights_only=True)
    tower, tower_state = load_model(models / "tower.pt", "cpu")
    if (
        state["tower"] != protocol["model_sha256"]["tower.pt"]
        or state["step"] != protocol["step"]
        or tower_state["cutoff_day"] != 14
        or tower_state["vocabulary"]
        != len(np.load(models / "vocab.npy", mmap_mode="r"))
    ):
        raise ValueError("the ranker and frozen vocabulary do not match")
    model = Universal(tower, state["fields"])
    missing, extra = model.load_state_dict(state["state"], strict=False)
    if extra or any(not name.startswith("tower.") for name in missing):
        raise ValueError("incompatible neural ranker checkpoint")
    tree = models / "lambdarank.txt"
    booster = lgb.Booster(model_file=str(tree))
    if (
        tuple(booster.feature_name()) != FEATURES
        or booster.current_iteration() != protocol["trees"]
    ):
        raise ValueError("incompatible LambdaRank checkpoint")
    return (
        model.cuda().eval(),
        tree,
        {
            "fields": list(state["fields"]),
            "history": HISTORY,
            "pool": POOL,
            "bf16_inference_batch": protocol["bf16_inference_batch"],
        },
    )


def prepare_shard(data, models, path, index):
    folder = path / "fold"
    folder.mkdir(parents=True, exist_ok=True)
    graph = models / "graph.parquet"
    query = f"SELECT * FROM requests WHERE hash(user_id)%{SHARDS}={index}"
    receipt = folder / "manifest.json"
    if not receipt.is_file():
        with connect(folder) as db:
            load_inputs(db, data)
            build(
                db,
                0,
                prepared_queries=query,
                extended=True,
                generate_labels=False,
                item_cache=path.parent / "item_activity.parquet",
            )
            build_base_candidates(db, 0)
            db.execute(f"""
                CREATE TEMP TABLE protected_base AS SELECT request_id,item_id,
                    row_number() OVER(PARTITION BY request_id
                        ORDER BY ({BASE_POOL}) DESC,pop DESC,item_id) AS base_pos
                FROM features QUALIFY base_pos<=100
            """)
            db.execute("DROP TABLE features")
            graph_proposals(db, graph, 0)
            # Keep the protected baseline candidates before filling with the wider pool.
            db.execute("""
                CREATE TEMP VIEW extra_candidates AS
                SELECT request_id,item_id FROM protected_base
                UNION SELECT request_id,item_id FROM graph_tail
            """)
            build_graph(db, 0)
            build_candidates(db, 0, POOL, extra=True, protected=True)
            save_table(db, "FROM queries", folder / "queries.parquet")
            save_table(db, "FROM features", folder / "features.parquet")
        record(
            receipt,
            {"config": {"day": 0, "kind": "test", "shard": index, "shards": SHARDS}},
        )
    bridge(folder, path / "pack", models / "vocab.npy", data, pool=POOL, full=True)
    temporal_features(
        folder, path / "pack", graph, path / "extra", data=data, graph_day=1
    )
    restore_view_ties(path, index)


def restore_view_ties(path, index):
    # Equal timestamps made the historical last-view gap depend on DuckDB's tie order.
    # Pin only those ambiguous feature cells after validating the official input hashes.
    source = Path(__file__).with_name("frozen_view_ties.json")
    rows = json.loads(source.read_text(encoding="utf-8"))[str(index)]
    ready = json.loads((path / "extra/ready.json").read_text(encoding="utf-8"))
    col = ready["fields"].index("pair_gap_last_h")
    request_ids = np.load(path / "pack/request_ids.npy", mmap_mode="r")
    item_ids = np.load(path / "pack/ids.npy", mmap_mode="r")
    extra = np.load(path / "extra/extra.npy", mmap_mode="r+")
    for request, item, row, slot, value in rows:
        if request_ids[row] != request or item_ids[row, slot] != item:
            raise ValueError(
                f"{path}: historical tie-break no longer matches the candidate pool"
            )
        extra[row, slot, col] = value
    extra.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Score the original M14 ensemble from official Parquet inputs."
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--work", type=Path, default=Path("work/inference"))
    parser.add_argument("--output", type=Path, default=Path("reproduced/answer.csv"))
    parser.add_argument(
        "--shard",
        type=int,
        choices=range(SHARDS),
        help="only prepare and score this shard",
    )
    args = parser.parse_args()
    model, tree, config = checked_assets(args.data, args.models)
    indices = range(SHARDS) if args.shard is None else (args.shard,)
    for index in indices:
        path = args.work / f"shard-{index:02}"
        print(f"Shard {index + 1}/{SHARDS}", flush=True)
        prepare_shard(args.data, args.models, path, index)
        with connect(path) as db:
            db.execute(
                f"CREATE TEMP VIEW features AS FROM {relation(path / 'fold/features.parquet')}"
            )
            score(db, FullPack(path), model, tree, config)
            for table, filename in (
                ("nn_scores", "neural"),
                ("tree_scores", "lambdarank"),
            ):
                save_table(db, f"FROM {table}", path / f"{filename}_scores.parquet")
    if args.shard is None:
        reproduce(args.work, args.output, args.work)


if __name__ == "__main__":
    main()
