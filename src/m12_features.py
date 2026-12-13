import json
from pathlib import Path
from time import perf_counter
import numpy as np
from evaluation import save_table
from hybrid_rank import column_sql, manifest, relation
from m12_graph import ACTION_PAIRS
from pipeline import DAY, connect, load_inputs


HOUR = DAY // 24

ACTIONS = ("view", "favorite", "first_text_message")

USER_WINDOWS = (1, 6, 24, 72, 168, 336)

PAIR_WINDOWS = (1, 6, 24, 72, 168)

SEG_WINDOWS = (6, 24, 72, 336)

GEO_WINDOWS = (6, 24, 168)

GRAPH = (
    "support",
    "support_1h",
    "transitions",
    "transition_gap",
    "probability",
    "lift",
    "pmi",
    "out_degree",
    "edge_score",
    *(f"t{a}{b}" for a, b in ACTION_PAIRS),
)


def volume(prefix, windows, cutoff):
    return {
        f"{prefix}_{name}_{hours}h": f"count(*) FILTER(WHERE kind={kind} AND moment>={cutoff - hours * HOUR})"
        for kind, name in enumerate(("v", "f", "c"), 1)
        for hours in windows
    }


def expressions(values):
    return ", ".join(f"{form} AS {name}" for name, form in values.items())


def init_events(db, cutoff, source="history"):
    db.execute(f"""
        CREATE TEMP TABLE events AS
        SELECT h.user_id,h.item_id,h.microcat_id,h.region_id,h.location_id,
               h.event_time_offset_us AS moment,
               CASE h.event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2 ELSE 3 END AS kind
        FROM {source} h SEMI JOIN (SELECT DISTINCT user_id FROM q) u USING(user_id)
        WHERE h.event_time_offset_us>={cutoff - 14 * DAY} AND h.event_time_offset_us<{cutoff}
    """)


def candidate_meta(db, cutoff, snapshot=None):
    if snapshot is not None:
        db.execute(f"""
            CREATE TEMP TABLE metadata AS
            SELECT item_id,location_id FROM {relation(snapshot)} SEMI JOIN indices USING(item_id)
        """)
        return
    if cutoff == 0:
        db.execute("""
            CREATE TEMP TABLE metadata AS
            SELECT item_id,location_id FROM catalog SEMI JOIN (SELECT DISTINCT item_id FROM indices) i USING(item_id)
        """)
        return
    db.execute(f"""
        CREATE TEMP TABLE metadata AS
        SELECT h.item_id,arg_max(h.location_id,(h.event_time_offset_us,h.microcat_id,h.region_id,h.location_id))
                         AS location_id
        FROM history h SEMI JOIN (SELECT DISTINCT item_id FROM indices) i USING(item_id)
        WHERE h.event_time_offset_us>={cutoff - 14 * DAY} AND h.event_time_offset_us<{cutoff}
            AND h.microcat_id IS NOT NULL AND h.region_id IS NOT NULL GROUP BY h.item_id
    """)


def aggregates(db, cutoff):
    user, segment = (
        volume("usr", USER_WINDOWS, cutoff),
        volume("seg", SEG_WINDOWS, cutoff),
    )
    geo, pair = volume("geo", GEO_WINDOWS, cutoff), volume("pair", PAIR_WINDOWS, cutoff)
    pair.update(
        {
            "pair_gap_last_h": "arg_max((moment-previous)/3600000000.0,moment) FILTER(WHERE kind=1)",
            "pair_gap_max_h": "max((moment-previous)/3600000000.0) FILTER(WHERE kind=1)",
            "pair_gap_avg_h": "avg((moment-previous)/3600000000.0) FILTER(WHERE kind=1)",
            "pair_gap_min_h": "min((moment-previous)/3600000000.0) FILTER(WHERE kind=1)",
            "pair_gap_std_h": "stddev_pop((moment-previous)/3600000000.0) FILTER(WHERE kind=1)",
            "pair_view_span_h": "(max(moment) FILTER(WHERE kind=1)-min(moment) FILTER(WHERE kind=1))/3600000000.0",
            "pair_v_sessions": "count(*) FILTER(WHERE kind=1 AND (previous IS NULL OR moment-previous>1800000000))",
            "pair_unique_days": "count(DISTINCT floor(moment/86400000000.0)) FILTER(WHERE kind=1)",
            "pair_fav_since_first_view_h": "(min(moment) FILTER(WHERE kind=2)-min(moment) FILTER(WHERE kind=1))/3600000000.0",
            "pair_fav_since_last_view_h": "(max(moment) FILTER(WHERE kind=2)-max(moment) FILTER(WHERE kind=1))/3600000000.0",
            "pair_fav_after_view": "count(*) FILTER(WHERE kind=2 AND earliest_view<moment)",
            "pair_view_after_fav": "count(*) FILTER(WHERE kind=1 AND earliest_fav<moment)",
            "pair_age_first_fav_h": f"({cutoff}-min(moment) FILTER(WHERE kind=2))/3600000000.0",
        }
    )
    user.update(
        {
            "usr_active_days": "count(DISTINCT floor(moment/86400000000.0))",
            "usr_locations": "count(DISTINCT location_id)",
            "usr_segments": "count(DISTINCT (microcat_id,region_id))",
            "usr_viewed_items_24h": f"count(DISTINCT item_id) FILTER(WHERE kind=1 AND moment>={cutoff - DAY})",
        }
    )
    segment.update(
        {
            "seg_viewed_items_24h": f"count(DISTINCT item_id) FILTER(WHERE kind=1 AND moment>={cutoff - DAY})",
            "seg_viewed_items_14d": "count(DISTINCT item_id) FILTER(WHERE kind=1)",
            "seg_favorited_items": "count(DISTINCT item_id) FILTER(WHERE kind=2)",
            "seg_last_contact_age_h": f"({cutoff}-max(moment) FILTER(WHERE kind=3))/3600000000.0",
            "seg_last_favorite_age_h": f"({cutoff}-max(moment) FILTER(WHERE kind=2))/3600000000.0",
        }
    )
    geo["geo_last_age_h"] = f"({cutoff}-max(moment))/3600000000.0"
    db.execute(
        f"CREATE TEMP TABLE users AS SELECT user_id,{expressions(user)} FROM events GROUP BY user_id"
    )
    db.execute(f"""
        CREATE TEMP TABLE segments AS
        SELECT user_id,microcat_id,region_id,{expressions(segment)}
        FROM events SEMI JOIN (SELECT DISTINCT user_id,microcat_id,region_id FROM q) s USING(user_id,microcat_id,region_id)
        GROUP BY user_id,microcat_id,region_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE places AS
        SELECT user_id,location_id,{expressions(geo)}
        FROM events WHERE location_id IS NOT NULL GROUP BY user_id,location_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE pair_history AS
        WITH matched AS (
            SELECT e.* FROM events e
            SEMI JOIN (SELECT DISTINCT q.user_id,i.item_id FROM indices i JOIN q USING(qi)) p USING(user_id,item_id)
        ), ordered AS (
            SELECT *,lag(moment) OVER (PARTITION BY user_id,item_id,kind ORDER BY moment) AS previous,
                min(moment) FILTER(WHERE kind=1) OVER (PARTITION BY user_id,item_id) AS earliest_view,
                min(moment) FILTER(WHERE kind=2) OVER (PARTITION BY user_id,item_id) AS earliest_fav
            FROM matched
        )
        SELECT user_id,item_id,{expressions(pair)} FROM ordered GROUP BY user_id,item_id
    """)
    return user, segment, geo, pair


def feature_view(db, cutoff, graph, base):
    user, segment, geo, pair = aggregates(db, cutoff)
    graph_part = ", ".join(
        f"{alias}.{field} AS {prefix}_{field}"
        for alias, prefix in (("g", "out"), ("r", "in"))
        for field in GRAPH
    )
    derived = {
        "recent_view_share": "(p.pair_v_6h+0.1)/(p.pair_v_72h+0.5)",
        "recent_views_vs_prior_day": "(p.pair_v_24h+0.5)/(p.pair_v_72h-p.pair_v_24h+1.0)",
        "recent_favorite_share": "(p.pair_f_6h+0.1)/(p.pair_f_168h+0.5)",
        "segment_view_share_6h": "(s.seg_v_6h+0.5)/(u.usr_v_6h+2.0)",
        "segment_view_share_14d": "(s.seg_v_336h+0.5)/(u.usr_v_336h+2.0)",
        "segment_favorite_share_14d": "(s.seg_f_336h+0.5)/(u.usr_f_336h+2.0)",
        "segment_contact_share_14d": "(s.seg_c_336h+0.5)/(u.usr_c_336h+2.0)",
        "segment_recent_vs_old": "(s.seg_v_24h+1)/(s.seg_v_336h-s.seg_v_24h+14)",
        "geo_view_share_recent": "(l.geo_v_24h+0.5)/(u.usr_v_24h+2.0)",
        "geo_view_share_week": "(l.geo_v_168h+0.5)/(u.usr_v_168h+2.0)",
        "geo_contact_share_week": "(l.geo_c_168h+0.5)/(u.usr_c_168h+2.0)",
        "geo_favorite_share_week": "(l.geo_f_168h+0.5)/(u.usr_f_168h+2.0)",
        "alternative_views_6h": "greatest(s.seg_v_6h-coalesce(p.pair_v_6h,0),0)",
        "alternative_views_24h": "greatest(s.seg_v_24h-coalesce(p.pair_v_24h,0),0)",
        "alternative_favs_24h": "greatest(s.seg_f_24h-coalesce(p.pair_f_24h,0),0)",
        "specific_view_share_24h": "p.pair_v_24h/(1+s.seg_v_24h)",
        "specific_fav_share_24h": "p.pair_f_24h/(1+s.seg_f_24h)",
        "item_view_rate": "(f.item_views+1)/(f.item_users+10)",
        "item_contact_per_view": "(f.item_contacts+1)/(f.item_views+40)",
        "item_favorite_per_view": "(f.item_favorites+1)/(f.item_views+20)",
        "item_interaction_acceleration": "(f.item_day+1)/(f.item_three_days-f.item_day+3)",
        "item_fresh_activity": "(f.item_three_days+1)/(f.item_first_age-f.item_last_age+1)",
        "item_active_span": "f.item_first_age-f.item_last_age",
        "item_contact_vs_favorite": "(f.item_contacts+1)/(f.item_favorites+10)",
        "item_daily_reach": "(f.item_day+1)/(f.item_users+10)",
        "item_contact_x_interest": "f.item_conversion*ln(1+coalesce(p.pair_v_168h,0))",
        "item_geo_x_preference": "f.item_conversion*l.geo_v_168h/(1+u.usr_v_168h)",
        "query_view_share_recent": "p.pair_v_6h/(1+sum(coalesce(p.pair_v_6h,0)) OVER w)",
        "query_favorite_share_week": "p.pair_f_168h/(1+sum(coalesce(p.pair_f_168h,0)) OVER w)",
        "query_recent_interest_gap": "p.pair_v_24h-max(p.pair_v_24h) OVER w",
        "query_gap_to_best_contact_rate": "f.item_conversion-max(f.item_conversion) OVER w",
        "query_contact_rate_vs_mean": "f.item_conversion-avg(f.item_conversion) OVER w",
        "query_trend_vs_mean": "f.item_trend-avg(f.item_trend) OVER w",
        "query_geo_vs_mean": "l.geo_v_168h-avg(l.geo_v_168h) OVER w",
        "query_repeat_gap_vs_mean": "p.pair_gap_avg_h-avg(p.pair_gap_avg_h) OVER w",
        "query_edge_vs_max": "g.edge_score-max(g.edge_score) OVER w",
    }
    db.execute(f"""
        CREATE TEMP VIEW extra AS
        SELECT i.qi,i.slot,
               {", ".join(f"u.{n}" for n in user)},{", ".join(f"s.{n}" for n in segment)},
               {", ".join(f"l.{n}" for n in geo)},{", ".join(f"p.{n}" for n in pair)},
               {graph_part},{expressions(derived)}
        FROM indices i JOIN q USING(qi) LEFT JOIN metadata m ON m.item_id=i.item_id
        LEFT JOIN users u ON u.user_id=q.user_id
        LEFT JOIN segments s ON s.user_id=q.user_id AND s.microcat_id=q.microcat_id AND s.region_id=q.region_id
        LEFT JOIN places l ON l.user_id=q.user_id AND l.location_id=m.location_id
        LEFT JOIN pair_history p ON p.user_id=q.user_id AND p.item_id=i.item_id
        LEFT JOIN {graph} g ON g.seed=q.anchor_item_id AND g.item_id=i.item_id
            AND g.microcat_id=q.microcat_id AND g.region_id=q.region_id
        LEFT JOIN {graph} r ON r.item_id=q.anchor_item_id AND r.seed=i.item_id
            AND r.microcat_id=q.microcat_id AND r.region_id=q.region_id
        LEFT JOIN {base} f ON f.request_id=q.request_id AND f.item_id=i.item_id
        WINDOW w AS (PARTITION BY i.qi)
    """)
    return (
        *user,
        *segment,
        *geo,
        *pair,
        *(f"{d}_{field}" for d in ("out", "in") for field in GRAPH),
        *derived,
    )


def prepare(
    fold,
    pack,
    graph_path,
    output,
    *,
    data=Path("data"),
    graph_day=None,
    save_label_segments=True,
):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    day = manifest(fold)["config"]["day"]
    if graph_day is None:
        graph_day = int(graph_path.stem.rsplit("-", 1)[-1])
    if graph_day < day:
        raise ValueError(f"{graph_path} uses events from after the cutoff of {fold}")
    if (output / "ready.json").is_file():
        existing = json.loads((output / "ready.json").read_text())
        if existing["day"] != day or existing.get("graph_day", graph_day) != graph_day:
            raise ValueError(
                "the feature cache belongs to another temporal configuration"
            )
        return
    cutoff = -day * DAY
    request_ids = np.load(pack / "request_ids.npy", mmap_mode="r")
    ids = np.load(pack / "ids.npy", mmap_mode="r")
    valid = np.load(pack / "valid.npy", mmap_mode="r")
    row, col = np.nonzero(valid)
    with connect(output) as db:
        load_inputs(db, data)
        db.register(
            "row_keys",
            {"request_id": request_ids, "qi": np.arange(len(ids), dtype=np.int32)},
        )
        db.register(
            "indices",
            {
                "qi": row.astype(np.int32),
                "slot": col.astype(np.int16),
                "item_id": ids[row, col],
            },
        )
        db.execute(
            f"CREATE TEMP TABLE q AS FROM {relation(fold / 'queries.parquet')} JOIN row_keys USING(request_id)"
        )
        init_events(db, cutoff)
        candidate_meta(db, cutoff, manifest(fold)["config"].get("validation_items"))
        fields = feature_view(
            db, cutoff, relation(graph_path), relation(fold / "features.parquet")
        )
        raw = db.execute(f"SELECT qi,slot,{column_sql(fields)} FROM extra").fetchnumpy()
        if len(raw["qi"]) != len(row):
            raise ValueError(f"{fold} produced duplicate or missing candidate rows")
        numeric = np.lib.format.open_memmap(
            output / "extra.npy",
            mode="w+",
            dtype=np.float16,
            shape=(*ids.shape, len(fields)),
        )
        for index, name in enumerate(fields):
            value = raw[name]
            numeric[raw["qi"], raw["slot"], index] = np.sign(value) * np.log1p(
                np.abs(value)
            )
        numeric.flush()
        if cutoff and save_label_segments:
            labels = relation(fold / "labels.parquet")
            save_table(
                db,
                f"""
                SELECT l.request_id,l.item_id,bool_or(h.item_id IS NOT NULL) AS seen
                FROM {labels} l JOIN q USING(request_id)
                LEFT JOIN history h ON h.user_id=q.user_id AND h.item_id=l.item_id
                    AND h.event_type='view' AND h.event_time_offset_us<{cutoff}
                GROUP BY l.request_id,l.item_id
            """,
                output / "label_segments.parquet",
            )
    result = {
        "fields": fields,
        "day": day,
        "graph_day": graph_day,
        "rows": len(row),
        "seconds": perf_counter() - started,
    }
    (output / "ready.json").write_text(json.dumps(result, indent=2))
    print(
        f"{output.name}: {len(fields)} new temporal features in {result['seconds']:.1f}s",
        flush=True,
    )
