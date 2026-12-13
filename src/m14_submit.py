import numpy as np
from m12_metrics import fusion, sorted_scores
from m14_eval import raw_tree
from m14_rank import infer
from retrieval import FEATURES


PARTS = (("tree", 0.5), ("nn", 0.5))


def require_zero(db, **checks):
    for label, query in checks.items():
        value = db.execute(query).fetchone()[0]
        if value:
            raise ValueError(f"{label}: {value}")


def same_rows(left, right, fields):
    return f"""
        SELECT count(*) FROM ({left}) a FULL JOIN ({right}) b USING({fields})
        WHERE a.request_id IS NULL OR b.request_id IS NULL
    """


def score(db, pack, model, tree, config, *, until=float("inf")):
    if (
        list(pack.fields) != config["fields"]
        or pack.history.shape[1] != config["history"]
        or pack.ids.shape[1] != config["pool"]
        or pack.info.get("full") is not True
    ):
        raise ValueError(f"{pack.path}: validation and serving schemas differ")
    scores = infer(model, pack, until, config["bf16_inference_batch"])
    row, col = np.nonzero(pack.valid)
    db.register(
        "packed_rows",
        {
            "request_id": pack.request_ids[row],
            "item_id": pack.ids[row, col],
            "pool_pos": col + 1,
            "score": scores[row, col],
        },
    )
    require_zero(
        db,
        packed_positions=same_rows(
            "FROM features", "FROM packed_rows", "request_id,item_id,pool_pos"
        ),
    )
    db.execute(
        "CREATE TEMP TABLE nn_scores AS SELECT request_id,item_id,score FROM packed_rows"
    )
    db.unregister("packed_rows")
    raw_tree(db, "features", tree, FEATURES, "tree_scores")
    require_zero(
        db,
        neural_nonfinite="SELECT count(*) FROM nn_scores WHERE NOT isfinite(score) OR score IS NULL",
        tree_nonfinite="SELECT count(*) FROM tree_scores WHERE NOT isfinite(score) OR score IS NULL",
        different_branch_pairs=same_rows(
            "FROM tree_scores", "FROM nn_scores", "request_id,item_id"
        ),
    )
    fuse_scores(db)


def fuse_scores(db):
    for name in ("tree", "nn"):
        db.execute(
            f"CREATE TEMP TABLE {name} AS {sorted_scores(f'FROM {name}_scores')}"
        )
    db.execute(
        f"CREATE TEMP TABLE merged AS {fusion([(f'FROM {name}', w) for name, w in PARTS])}"
    )
    independent = """
        SELECT request_id,item_id,fused_pos AS pos FROM (
            SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id
                ORDER BY 0.5/(10+a.pos)+0.5/(10+b.pos) DESC,item_id) AS fused_pos
            FROM tree a JOIN nn b USING(request_id,item_id) QUALIFY fused_pos<=10
        )
    """
    require_zero(
        db,
        rrf_top10_disagreement=same_rows(
            "FROM merged WHERE pos<=10", independent, "request_id,item_id,pos"
        ),
    )
