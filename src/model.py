from time import perf_counter

from pipeline import DAY, sql_path


def stage(db, name, query):
    started = perf_counter()
    db.execute(f"CREATE TEMP TABLE {name} AS {query}")
    print(f"{name}: {perf_counter() - started:.1f}s", flush=True)


def build(
    db,
    cutoff,
    validation=False,
    sample_size=40_000,
    shard=0,
    shards=1,
    *,
    prepared_queries=None,
    extended=False,
    item_cache=None,
    validation_items=None,
    generate_labels=True,
):
    def create(name, query):
        stage(db, name, query)

    before = f"event_time_offset_us < {cutoff}"
    if validation:
        metadata = (
            f"SELECT * FROM read_parquet({sql_path(validation_items)})"
            if validation_items is not None
            else f"""
            SELECT item_id, unnest(arg_max(
                struct_pack(microcat_id := microcat_id, region_id := region_id,
                            location_id := location_id),
                (event_time_offset_us, microcat_id, region_id, location_id)))
            FROM history WHERE {before} AND event_time_offset_us >= {cutoff - 14 * DAY}
                AND microcat_id IS NOT NULL AND region_id IS NOT NULL
            GROUP BY item_id
            """
        )
        create("items", metadata)
        query_source = f"""
            SELECT concat('v_', user_id, '_', item_id) AS request_id, user_id,
                   item_id AS anchor_item_id, max(event_time_offset_us) AS anchor_view_offset_us
            FROM history
            WHERE {before} AND event_time_offset_us >= {cutoff - DAY // 4}
                AND event_type = 'view'
            GROUP BY user_id, item_id
            ORDER BY hash(user_id, item_id), user_id, item_id LIMIT {sample_size}
        """
    else:
        create(
            "items",
            "SELECT * FROM catalog WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL",
        )
        query_source = (
            f"SELECT * FROM requests WHERE hash(user_id) % {shards} = {shard}"
        )
    if prepared_queries is not None:
        query_source = prepared_queries
    create("query_input", query_source)
    create(
        "queries",
        """
        SELECT q.*, c.microcat_id, c.region_id, c.location_id
        FROM query_input q LEFT JOIN items c ON c.item_id = q.anchor_item_id
    """,
    )
    db.execute("DROP TABLE query_input")
    extra_events = (
        """
        , min(event_time_offset_us) AS first_seen
        , max(event_time_offset_us) FILTER (WHERE event_type = 'view') AS last_view
        , count(*) FILTER (WHERE event_type = 'view') AS views
        , count(*) FILTER (WHERE event_type = 'favorite') AS favorites
        , count(*) AS user_item_events
        , arg_max(CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END,
                  (event_time_offset_us, event_type)) AS last_event_type
    """
        if extended
        else ""
    )
    create(
        "user_events",
        f"""
        SELECT user_id, item_id, max(event_time_offset_us) AS last_seen,
               max(event_time_offset_us) FILTER (WHERE event_type = 'favorite') AS last_favorite,
               bool_or(event_type = 'first_text_message') AS contacted {extra_events}
        FROM history SEMI JOIN (SELECT DISTINCT user_id FROM queries) USING (user_id)
        WHERE {before} GROUP BY user_id, item_id
    """,
    )
    if validation and generate_labels:
        create(
            "labels",
            f"""
            WITH future AS (
                SELECT DISTINCT user_id, item_id
                FROM history SEMI JOIN (SELECT DISTINCT user_id FROM queries) USING (user_id)
                WHERE event_type = 'first_text_message'
                  AND event_time_offset_us >= {cutoff}
                  AND event_time_offset_us < {cutoff + DAY}
                EXCEPT SELECT user_id, item_id FROM user_events WHERE contacted
            )
            SELECT q.request_id, f.item_id FROM future f
            JOIN items i USING (item_id)
            JOIN queries q USING (user_id, microcat_id, region_id)
            WHERE f.item_id <> q.anchor_item_id
        """,
        )
    item_events = (
        f"""
        , count(*) FILTER (WHERE event_type = 'view') AS item_views
        , count(*) FILTER (WHERE event_type = 'favorite') AS item_favorites
        , count(*) FILTER (WHERE event_type = 'first_text_message') AS item_contacts
        , count(*) FILTER (WHERE event_time_offset_us >= {cutoff - DAY}) AS item_day
        , count(*) FILTER (WHERE event_time_offset_us >= {cutoff - 3 * DAY}) AS item_three_days
        , min(event_time_offset_us) AS item_first
        , max(event_time_offset_us) AS item_last
    """
        if extended
        else ""
    )
    aggregate = f"""
        SELECT item_id,
               sum(CASE event_type WHEN 'first_text_message' THEN 5
                                    WHEN 'favorite' THEN 3 ELSE 1 END *
                   CASE WHEN event_time_offset_us >= {cutoff - DAY} THEN 4
                        WHEN event_time_offset_us >= {cutoff - 3 * DAY} THEN 2 ELSE 1 END) AS pop,
               count(*) AS activity {item_events}
        FROM history
        WHERE {before} AND event_time_offset_us >= {cutoff - 14 * DAY}
    """
    if extended:
        aggregate = f"""
            WITH pairs AS ({aggregate} GROUP BY item_id,user_id)
            SELECT item_id, sum(pop) AS pop,sum(activity) AS activity,count(*) AS item_users,
                   sum(item_views) AS item_views,sum(item_favorites) AS item_favorites,
                   sum(item_contacts) AS item_contacts,sum(item_day) AS item_day,
                   sum(item_three_days) AS item_three_days,min(item_first) AS item_first,
                   max(item_last) AS item_last
            FROM pairs GROUP BY item_id
        """
    else:
        aggregate += " GROUP BY item_id"
    if item_cache is not None and item_cache.exists():
        cached_columns = "*" if extended else "item_id,pop,activity"
        create(
            "popularity",
            f"SELECT {cached_columns} FROM read_parquet({sql_path(item_cache)})",
        )
    else:
        create("popularity", aggregate)
        if extended and item_cache is not None:
            item_cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = item_cache.with_suffix(".part")
            db.execute(
                f"COPY popularity TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            temporary.replace(item_cache)
    create(
        "segments",
        """
        SELECT DISTINCT microcat_id, region_id FROM queries WHERE microcat_id IS NOT NULL
    """,
    )
    item_columns = (
        """, p.item_views, p.item_favorites, p.item_contacts, p.item_users,
                         p.item_day, p.item_three_days, p.item_first, p.item_last"""
        if extended
        else ""
    )
    create(
        "segment_pop",
        f"""
        SELECT i.*, coalesce(p.pop, 0) AS pop, coalesce(p.activity, 0) AS activity {item_columns}
        FROM items i JOIN segments USING (microcat_id, region_id)
        LEFT JOIN popularity p USING (item_id)
    """,
    )
    create(
        "regional",
        """
        SELECT item_id, microcat_id, region_id,
               row_number() OVER (PARTITION BY microcat_id, region_id ORDER BY pop DESC, item_id) AS pos
        FROM segment_pop QUALIFY pos <= 180
    """,
    )
    create(
        "local",
        """
        SELECT i.item_id, i.microcat_id, i.region_id, i.location_id,
               row_number() OVER (PARTITION BY i.microcat_id, i.region_id, i.location_id
                                  ORDER BY i.pop DESC, i.item_id) AS pos
        FROM segment_pop i SEMI JOIN (
            SELECT DISTINCT microcat_id, region_id, location_id
            FROM queries WHERE location_id IS NOT NULL
        ) q USING (microcat_id, region_id, location_id)
        QUALIFY pos <= 80
    """,
    )
    if extended:
        return
    build_base_candidates(db, cutoff)
    for name in (
        "items",
        "user_events",
        "popularity",
        "segments",
        "segment_pop",
        "regional",
        "local",
    ):
        if validation or name not in ("segment_pop", "user_events"):
            db.execute(f"DROP TABLE {name}")


def build_base_neighbors(db, cutoff):
    before = f"event_time_offset_us < {cutoff}"

    def create(name, query):
        stage(db, name, query)

    create(
        "anchor_events",
        f"""
        SELECT user_id, item_id, max(event_time_offset_us) AS moment,
               max(CASE event_type WHEN 'first_text_message' THEN 3
                                  WHEN 'favorite' THEN 2 ELSE 1 END) AS strength
        FROM history SEMI JOIN (SELECT DISTINCT anchor_item_id AS item_id FROM queries) USING (item_id)
        WHERE {before} AND event_time_offset_us >= {cutoff - 14 * DAY}
        GROUP BY user_id, item_id
    """,
    )
    create(
        "context",
        f"""
        WITH interactions AS (
            SELECT user_id, item_id, max(event_time_offset_us) AS moment,
                   max(CASE event_type WHEN 'first_text_message' THEN 3
                                      WHEN 'favorite' THEN 2 ELSE 1 END) AS strength
            FROM history SEMI JOIN (SELECT DISTINCT user_id FROM anchor_events) USING (user_id)
            WHERE {before} AND event_time_offset_us >= {cutoff - 14 * DAY}
            GROUP BY user_id, item_id
        )
        SELECT t.*, i.microcat_id, i.region_id
        FROM interactions t JOIN segment_pop i USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY user_id, i.microcat_id, i.region_id ORDER BY moment DESC, item_id
        ) <= 30
    """,
    )
    create(
        "neighbors",
        f"""
        WITH edges AS (
            SELECT a.item_id AS anchor_item_id, b.item_id, count(*) AS support,
                   sum(CAST(
                       100.0 * (a.strength + b.strength) /
                       (1.0 + abs(a.moment - b.moment) / {DAY})
                       AS BIGINT)) AS strength
            FROM anchor_events a JOIN items i USING (item_id)
            JOIN context b ON a.user_id = b.user_id
                          AND i.microcat_id = b.microcat_id AND i.region_id = b.region_id
            WHERE a.item_id <> b.item_id AND abs(a.moment - b.moment) <= {3 * DAY}
            GROUP BY a.item_id, b.item_id
        )
        SELECT e.*, strength / pow(15 + i.activity, 0.4) AS similarity,
               row_number() OVER (PARTITION BY anchor_item_id ORDER BY similarity DESC, e.item_id) AS pos
        FROM edges e JOIN segment_pop i USING (item_id) QUALIFY pos <= 100
    """,
    )
    db.execute("DROP TABLE anchor_events")
    db.execute("DROP TABLE context")


def build_base_candidates(db, cutoff, *, cached_neighbors=False):
    if not cached_neighbors:
        build_base_neighbors(db, cutoff)

    def create(name, query):
        stage(db, name, query)

    create(
        "popular_candidates",
        """
        SELECT q.request_id, p.item_id, p.pos AS reg_pos, NULL::BIGINT AS local_pos
        FROM queries q JOIN regional p USING (microcat_id, region_id)
        UNION ALL
        SELECT q.request_id, p.item_id, NULL, p.pos
        FROM queries q JOIN local p USING (microcat_id, region_id, location_id)
    """,
    )
    create(
        "candidates",
        f"""
        WITH sources AS (
            SELECT request_id, item_id, reg_pos, local_pos, NULL::BIGINT AS i2i_pos,
                   NULL::DOUBLE AS similarity, NULL::BIGINT AS support, false AS personal
            FROM popular_candidates
            UNION ALL
            SELECT q.request_id, n.item_id, NULL, NULL, n.pos, n.similarity, n.support, false
            FROM queries q JOIN neighbors n USING (anchor_item_id)
            UNION ALL
            SELECT q.request_id, e.item_id, NULL, NULL, NULL, NULL, NULL, true
            FROM queries q JOIN user_events e USING (user_id)
            JOIN segment_pop i ON i.item_id = e.item_id
                              AND i.microcat_id = q.microcat_id AND i.region_id = q.region_id
            WHERE NOT e.contacted AND e.item_id <> q.anchor_item_id
            QUALIFY row_number() OVER (
                PARTITION BY q.request_id ORDER BY
                    greatest(e.last_seen, e.last_favorite + {DAY}) DESC, e.item_id
            ) <= 100
        ), unique_items AS (
            SELECT request_id, item_id, min(reg_pos) AS reg_pos, min(local_pos) AS local_pos,
                   min(i2i_pos) AS i2i_pos, max(similarity) AS similarity, max(support) AS support,
                   bool_or(personal) AS personal
            FROM sources GROUP BY request_id, item_id
        )
        SELECT s.*, i.pop, coalesce(q.location_id = i.location_id, false) AS same_location,
               ({cutoff} - e.last_seen) / {DAY}.0 AS seen_age,
               ({cutoff} - e.last_favorite) / {DAY}.0 AS favorite_age
        FROM unique_items s JOIN queries q USING (request_id)
        JOIN segment_pop i ON i.item_id = s.item_id
        LEFT JOIN user_events e ON e.item_id = s.item_id AND e.user_id = q.user_id
        WHERE s.item_id <> q.anchor_item_id AND NOT coalesce(e.contacted, false)
    """,
    )
    create(
        "features",
        """
            SELECT *, coalesce(1.0 / (15 + reg_pos), 0)
                  + coalesce(0.7 / (15 + local_pos), 0) AS popularity_score,
               coalesce(1.0 / (10 + i2i_pos), 0) AS neighbor_score,
               coalesce(0.095 / (1 + seen_age), 0) AS seen_score,
               coalesce(0.09 / (1 + favorite_age / 3), 0) AS favorite_score
        FROM candidates
    """,
    )
    for name in (
        "neighbors",
        "popular_candidates",
        "candidates",
    ):
        db.execute(f"DROP TABLE {name}")
