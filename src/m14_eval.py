import lightgbm as lgb
from hybrid_rank import column_sql, matrix


def raw_tree(db, src, model, fields, out, condition="true"):
    data = db.execute(
        f"SELECT request_id,item_id,{column_sql(fields)} FROM {src} WHERE {condition}"
    ).fetchnumpy()
    booster = lgb.Booster(model_file=str(model))
    data["score"] = booster.predict(matrix(data, fields), num_threads=6)
    db.register(
        "tree_rows", {name: data[name] for name in ("request_id", "item_id", "score")}
    )
    db.execute(f"CREATE OR REPLACE TEMP TABLE {out} AS FROM tree_rows")
    db.unregister("tree_rows")
