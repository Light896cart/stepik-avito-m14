import json
from time import perf_counter
import numpy as np
from hybrid_rank import column_sql, manifest, relation
from neural import FIELDS, event_code, ids_sql
from pipeline import DAY, connect, load_inputs
from retrieval import FEATURES


HISTORY = 128

TRAIN_POOL = 64

POOL = 200

ADD = 20


def store(output, name, data):
    np.save(output / f"{name}.npy", data)


def assign(data, length, fields, width, dtype):
    output = np.zeros((length, width, len(fields)), dtype=dtype)
    if len(data["qi"]):
        output[data["qi"], data["pos"]] = np.column_stack(
            [data[name] for name in fields]
        )
    return output


def prepare(fold, output, vocab_path, data, neural=None, pool=None, *, full=False):
    output.mkdir(parents=True, exist_ok=True)
    config = manifest(fold)["config"]
    info = {"day": config["day"], "kind": config["kind"], "neural": str(neural or "")}
    if pool is not None:
        info["pool"] = pool
    if full:
        info["full"] = True
    receipt = output / "pack.json"
    if receipt.exists():
        if json.loads(receipt.read_text())["config"] != info:
            raise ValueError(f"{output} uses a different candidate pool")
        return
    before = -config["day"] * DAY
    started = perf_counter()
    vocab = np.load(vocab_path)
    train, test = config["kind"] == "train", config["kind"] == "test"
    width = pool or (TRAIN_POOL if train else POOL)
    features = relation(fold / "features.parquet")
    queries = relation(fold / "queries.parquet")
    labels = relation(fold / "labels.parquet")
    with connect(output) as db:
        load_inputs(db, data)
        db.register(
            "tokens",
            {"item_id": vocab, "token": np.arange(1, len(vocab) + 1, dtype=np.int32)},
        )
        if not test and not full:
            match = f"SEMI JOIN (SELECT DISTINCT request_id FROM {labels}) l USING(request_id)"
            if train:
                match += f" SEMI JOIN (SELECT DISTINCT request_id FROM {features} WHERE label=1 AND retrieve_pos<=200) p USING(request_id)"
        else:
            match = ""
        db.execute(f"""
            CREATE TEMP TABLE q AS SELECT q.*, (row_number() OVER (ORDER BY request_id)-1)::INT AS qi
            FROM {queries} q {match}
        """)
        keys = db.execute("SELECT request_id, user_id FROM q ORDER BY qi").fetchnumpy()
        n = len(keys["request_id"])
        if not n:
            raise ValueError(f"no requests in {fold}")
        db.execute(f"""
            CREATE TEMP TABLE events AS SELECT h.* FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM q) u USING(user_id)
            WHERE h.event_time_offset_us>={before - 14 * DAY} AND h.event_time_offset_us<{before}
        """)
        target = "0::INT" if test else "(l.item_id IS NOT NULL)::INT"
        truth = "" if test else f"LEFT JOIN {labels} l USING(request_id,item_id)"
        order = (
            "label DESC, retrieve_pos, item_id"
            if train and not full
            else "retrieve_pos,item_id"
        )
        if full:
            order = "pool_pos,item_id"
        if neural:
            db.execute(f"""
                CREATE TEMP TABLE novel AS
                SELECT n.request_id,n.item_id,n.pos,n.score FROM {relation(neural)} n
                SEMI JOIN q USING(request_id)
                ANTI JOIN (SELECT request_id,item_id FROM {features} WHERE retrieve_pos<={POOL - ADD})
                    f USING(request_id,item_id)
                WHERE n.channel='both'
                QUALIFY row_number() OVER(PARTITION BY n.request_id ORDER BY n.pos,n.item_id)<={ADD}
            """)
            source = f"""
                SELECT c.request_id,c.item_id,c.band,c.position,c.neural_score,f.*
                    EXCLUDE(request_id,item_id)
                FROM (
                    SELECT f.request_id,f.item_id,0 AS band,f.retrieve_pos AS position,NULL::FLOAT AS neural_score
                    FROM {features} f WHERE retrieve_pos<={POOL - ADD}
                    UNION ALL
                    SELECT request_id,item_id,1,pos,score FROM novel
                    UNION ALL
                    SELECT f.request_id,f.item_id,2,f.retrieve_pos,NULL::FLOAT
                    FROM {features} f ANTI JOIN novel n USING(request_id,item_id)
                    WHERE retrieve_pos>{POOL - ADD} AND retrieve_pos<={POOL}
                ) c LEFT JOIN {features} f USING(request_id,item_id)
            """
            order = "band, position, item_id"
        else:
            position = "pool_pos" if full else "retrieve_pos"
            source = f"SELECT *,NULL::FLOAT AS neural_score FROM {features} WHERE {position}<={pool or POOL}"
        db.execute(
            f"""
            CREATE TEMP TABLE pairs AS
            SELECT *, (row_number() OVER(PARTITION BY qi ORDER BY {order})-1)::INT AS pos
            FROM (
                SELECT f.*,q.qi,{target} AS is_relevant
                FROM ({source}) f JOIN q USING(request_id)
                {truth}
            )
            QUALIFY pos<{width}
        """.replace("label DESC", "is_relevant DESC")
        )
        if test:
            item_metadata = """
                SELECT item_id,microcat_id,region_id,location_id FROM catalog
                SEMI JOIN (SELECT DISTINCT item_id FROM pairs) p USING(item_id)
            """
        elif config.get("validation_items"):
            item_metadata = f"FROM {relation(config['validation_items'])} SEMI JOIN pairs USING(item_id)"
        else:
            item_metadata = f"""
                SELECT h.item_id,unnest(arg_max(struct_pack(microcat_id:=h.microcat_id,
                    region_id:=h.region_id,location_id:=h.location_id),
                    (h.event_time_offset_us,h.microcat_id,h.region_id,h.location_id)))
                FROM history h SEMI JOIN (SELECT DISTINCT item_id FROM pairs) p USING(item_id)
                WHERE h.event_time_offset_us>={before - 14 * DAY} AND h.event_time_offset_us<{before}
                    AND h.microcat_id IS NOT NULL AND h.region_id IS NOT NULL GROUP BY h.item_id
            """
        db.execute(f"CREATE TEMP TABLE item_metadata AS {item_metadata}")
        history = db.execute(f"""
            WITH recent AS (
                SELECT e.* FROM events e
                QUALIFY row_number() OVER(PARTITION BY user_id ORDER BY event_time_offset_us DESC,
                    item_id,event_type)<={HISTORY}
            )
            SELECT q.qi,(row_number() OVER(PARTITION BY q.qi ORDER BY e.event_time_offset_us DESC,
                       e.item_id,e.event_type)-1)::INT AS pos, coalesce(t.token,0) AS token,
                   {ids_sql("e")},{event_code("e.event_type")} AS kind,
                   least(8,floor(log2(1+({before}-e.event_time_offset_us)/{DAY / 24})))::INT AS gap
            FROM recent e JOIN q USING(user_id) LEFT JOIN tokens t USING(item_id)
        """).fetchnumpy()
        anchors = db.execute(f"""
            SELECT coalesce(t.token,0) AS token,{ids_sql("q")} FROM q
            LEFT JOIN tokens t ON q.anchor_item_id=t.item_id ORDER BY q.qi
        """).fetchnumpy()
        item = db.execute(f"""
            SELECT p.qi,p.pos,p.item_id,p.is_relevant,coalesce(t.token,0) AS token,{ids_sql("m")}
            FROM pairs p LEFT JOIN tokens t USING(item_id) LEFT JOIN item_metadata m USING(item_id)
        """).fetchnumpy()
        hist_keys = assign(history, n, (*FIELDS, "kind", "gap"), HISTORY, np.int32)
        store(output, "history", hist_keys)
        store(
            output,
            "anchors",
            np.column_stack([anchors[name] for name in FIELDS]).astype(np.int32),
        )
        store(output, "items", assign(item, n, FIELDS, width, np.int32))
        store(output, "request_ids", np.asarray(keys["request_id"], dtype=str))
        store(output, "users", keys["user_id"])
        ids = assign(item, n, ("item_id",), width, np.int32)[..., 0]
        valid = np.zeros((n, width), dtype=np.bool_)
        valid[item["qi"], item["pos"]] = True
        store(output, "ids", ids)
        store(output, "valid", valid)
        store(
            output, "labels", assign(item, n, ("is_relevant",), width, np.uint8)[..., 0]
        )
        if not test:
            sizes = db.execute(f"""
                SELECT count(l.item_id)::INT AS relevant
                FROM q LEFT JOIN {labels} l USING(request_id) GROUP BY q.qi ORDER BY q.qi
            """).fetchnumpy()["relevant"]
            store(output, "relevant", sizes)
        numeric = np.lib.format.open_memmap(
            output / "numeric.npy",
            mode="w+",
            dtype=np.float16,
            shape=(n, width, len(FEATURES) + 1),
        )
        columns = (*FEATURES, "neural_score")
        for start in range(0, len(columns), 16):
            names = columns[start : start + 16]
            chunk = db.execute(
                f"SELECT qi,pos,{column_sql(names)} FROM pairs"
            ).fetchnumpy()
            values = np.column_stack([chunk[name] for name in names])
            numeric[chunk["qi"], chunk["pos"], start : start + len(names)] = np.sign(
                values
            ) * np.log1p(np.abs(values))
        numeric.flush()
    result = {
        "config": info,
        "requests": n,
        "candidates": int(valid.sum()),
        "seconds": perf_counter() - started,
    }
    receipt.write_text(json.dumps(result, indent=2))
    print(f"{output.name}: {n} requests, {result['seconds']:.1f}s", flush=True)
