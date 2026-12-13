from functools import partial

from model import stage
from pipeline import DAY


FEATURES = (
    "reg_pos",
    "local_pos",
    "anchor_pos",
    "history_pos",
    "direct_pos",
    "neighbor_score",
    "history_similarity",
    "anchor_support",
    "anchor_contact_edges",
    "anchor_fav_edges",
    "transition_rate",
    "sources",
    "retrieve_score",
    "retrieve_pos",
    "relative_pop",
    "relative_neighbor",
    "pop",
    "item_views",
    "item_favorites",
    "item_contacts",
    "item_users",
    "item_day",
    "item_three_days",
    "item_first_age",
    "item_last_age",
    "item_conversion",
    "item_favorite_rate",
    "item_trend",
    "relative_anchor_pop",
    "conversion_difference",
    "same_location",
    "segment_size",
    "user_pairs",
    "user_views",
    "user_favorites",
    "user_contacts",
    "user_segment_pairs",
    "user_location_pairs",
    "location_affinity",
    "seen_age",
    "view_age",
    "favorite_age",
    "first_age",
    "views",
    "favorites",
    "user_item_events",
    "last_event_type",
    "observed_before_anchor",
    "anchor_gap",
    "view_span",
    "anchor_age",
    "close_to_latest_view",
)


def build_graph(db, cutoff):
    create = partial(stage, db)
    create(
        "request_history",
        """
        SELECT e.*, i.microcat_id,i.region_id,i.location_id
        FROM user_events e JOIN segment_pop i USING (item_id)
        WHERE (e.views > 0 OR e.favorites > 0)
    """,
    )
    create(
        "history_seeds",
        f"""
        SELECT q.request_id, e.item_id, e.last_seen, e.last_favorite,
               1.0 / (1.0 + ({cutoff}-e.last_seen)/{DAY}.0)
                    + CASE WHEN e.last_favorite IS NOT NULL THEN 0.6 ELSE 0 END AS weight
        FROM queries q JOIN request_history e USING (user_id,microcat_id,region_id)
        WHERE e.item_id<>q.anchor_item_id
        QUALIFY row_number() OVER (PARTITION BY q.request_id ORDER BY e.last_seen DESC,e.item_id)<=30
    """,
    )
    create(
        "graph_seeds",
        """
        SELECT anchor_item_id AS item_id FROM queries WHERE region_id IS NOT NULL
        UNION SELECT item_id FROM history_seeds
    """,
    )
    create(
        "seed_events",
        f"""
        SELECT h.user_id,h.item_id,
               max(event_time_offset_us) AS moment,
               max(event_time_offset_us) FILTER (WHERE event_type='view') AS saw,
               max(event_time_offset_us) FILTER (WHERE event_type='favorite') AS favored,
               max(CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END) AS quality
        FROM history h SEMI JOIN graph_seeds USING (item_id)
        WHERE event_time_offset_us >= {cutoff - 14 * DAY} AND event_time_offset_us < {cutoff}
        GROUP BY h.user_id,h.item_id
    """,
    )
    create(
        "graph_context",
        f"""
        WITH actions AS (
            SELECT h.user_id,h.item_id,max(event_time_offset_us) AS moment,
                   min(event_time_offset_us) FILTER (WHERE event_type='first_text_message') AS contact,
                   max(CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END) AS quality
            FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM seed_events) s USING (user_id)
            SEMI JOIN segment_pop USING (item_id)
            WHERE event_time_offset_us >= {cutoff - 14 * DAY} AND event_time_offset_us < {cutoff}
            GROUP BY h.user_id,h.item_id
        )
        SELECT a.*,i.microcat_id,i.region_id
        FROM actions a JOIN segment_pop i USING (item_id)
        QUALIFY row_number() OVER (PARTITION BY user_id,i.microcat_id,i.region_id
                                   ORDER BY moment DESC,item_id)<=24
    """,
    )
    create(
        "neighbors",
        f"""
        WITH edges AS (
            SELECT a.item_id AS seed, b.item_id, count(*) AS support,
                   sum(round(100.0*(a.quality+b.quality)/(1+abs(a.moment-b.moment)/{DAY}.0))::BIGINT) AS proximity,
                   count(*) FILTER(WHERE b.contact > a.saw AND b.contact-a.saw < {3 * DAY}) AS view_contact,
                   count(*) FILTER(WHERE b.contact > a.favored AND b.contact-a.favored < {3 * DAY}) AS favorite_contact
            FROM seed_events a JOIN segment_pop s ON a.item_id=s.item_id
            JOIN graph_context b ON a.user_id=b.user_id AND s.microcat_id=b.microcat_id
                AND s.region_id=b.region_id
            WHERE a.item_id<>b.item_id AND abs(a.moment-b.moment)<={3 * DAY}
            GROUP BY a.item_id,b.item_id
        ), totals AS (SELECT item_id,count(*) AS seed_users FROM seed_events GROUP BY item_id)
        SELECT e.*, (view_contact+favorite_contact)/(10.0+seed_users) AS transition_rate,
               (proximity+230*view_contact+380*favorite_contact)/pow(15+i.activity,0.42)
                   * support/(support+2.0) AS similarity,
               row_number() OVER (PARTITION BY e.seed ORDER BY similarity DESC,e.item_id) AS pos
        FROM edges e JOIN segment_pop i USING (item_id) JOIN totals t ON e.seed=t.item_id
        QUALIFY pos<=100
    """,
    )
    for relation in ("graph_seeds", "seed_events", "graph_context"):
        db.execute(f"DROP TABLE {relation}")


def build_candidates(
    db,
    cutoff,
    limit=500,
    training=False,
    *,
    extra=False,
    protected=False,
    keep_context=False,
):
    create = partial(stage, db)
    create(
        "segment_counts",
        """
        SELECT microcat_id,region_id,count(*) AS segment_size
        FROM segment_pop GROUP BY ALL
    """,
    )
    create(
        "user_stats",
        """
        SELECT user_id,count(*) AS user_pairs,sum(views) AS user_views,sum(favorites) AS user_favorites,
               count(*) FILTER (WHERE contacted) AS user_contacts
        FROM user_events GROUP BY user_id
    """,
    )
    create(
        "user_segments",
        """
        SELECT user_id,microcat_id,region_id,count(*) AS user_segment_pairs,
               max(last_view) AS latest_segment_view
        FROM request_history GROUP BY user_id,microcat_id,region_id
    """,
    )
    create(
        "user_places",
        """
        SELECT user_id,microcat_id,region_id,location_id,count(*) AS user_location_pairs
        FROM request_history GROUP BY user_id,microcat_id,region_id,location_id
    """,
    )
    create(
        "direct",
        f"""
        SELECT q.request_id,e.item_id,row_number() OVER (PARTITION BY q.request_id ORDER BY
               greatest(e.last_seen,e.last_favorite+{2 * DAY}) DESC,e.item_id) AS pos
        FROM queries q JOIN request_history e USING (user_id,microcat_id,region_id)
        WHERE NOT e.contacted AND e.item_id<>q.anchor_item_id
        QUALIFY pos<=300
    """,
    )
    create(
        "history_neighbors",
        """
        WITH scored AS (
            SELECT s.request_id,n.item_id,
                   sum(s.weight/(12+n.pos)) + max(s.weight/(10+n.pos)) AS history_similarity
            FROM history_seeds s JOIN neighbors n ON n.seed=s.item_id GROUP BY s.request_id,n.item_id
        )
        SELECT *, row_number() OVER (
            PARTITION BY request_id ORDER BY history_similarity DESC,item_id
        ) AS pos FROM scored QUALIFY pos<=200
    """,
    )
    create(
        "pooled",
        f"""
        WITH standard_proposals AS (
            SELECT q.request_id,r.item_id,r.pos AS reg_pos,NULL::BIGINT AS local_pos,
                   NULL::BIGINT AS anchor_pos,NULL::BIGINT AS history_pos,NULL::BIGINT AS direct_pos
            FROM queries q JOIN regional r USING (microcat_id,region_id)
            UNION ALL
            SELECT q.request_id,l.item_id,NULL,l.pos,NULL,NULL,NULL
            FROM queries q JOIN local l USING (microcat_id,region_id,location_id)
            UNION ALL
            SELECT q.request_id,n.item_id,NULL,NULL,n.pos,NULL,NULL
            FROM queries q JOIN neighbors n ON n.seed=q.anchor_item_id
            UNION ALL
            SELECT request_id,item_id,NULL,NULL,NULL,pos,NULL FROM history_neighbors
            UNION ALL
            SELECT request_id,item_id,NULL,NULL,NULL,NULL,pos FROM direct
            UNION ALL
            SELECT q.request_id,i.item_id,NULL,NULL,NULL,NULL,NULL
            FROM queries q JOIN segment_counts s USING (microcat_id,region_id)
            JOIN segment_pop i USING (microcat_id,region_id) WHERE s.segment_size<=200
        ), proposed AS (
            SELECT *,false AS added FROM standard_proposals
            {"UNION ALL SELECT request_id,item_id,NULL,NULL,NULL,NULL,NULL,true FROM extra_candidates" if extra else ""}
        )
        SELECT request_id,item_id,min(reg_pos) AS reg_pos,min(local_pos) AS local_pos,
               min(anchor_pos) AS anchor_pos,min(history_pos) AS history_pos,min(direct_pos) AS direct_pos,
               bool_and(added) AS added
        FROM proposed GROUP BY request_id,item_id
    """,
    )
    create(
        "retrieval_positions",
        f"""
        WITH scored AS (
            SELECT p.*,i.pop,n.similarity AS neighbor_score,
                   ({cutoff}-e.last_seen)/{DAY}.0 AS seen_age,
                   ({cutoff}-e.last_favorite)/{DAY}.0 AS favorite_age,
                   e.last_view IS NOT NULL AS viewed,
                   coalesce(0.7/(18+p.reg_pos),0)+coalesce(0.7/(12+p.local_pos),0)
                   +coalesce(1.0/(12+p.anchor_pos),0)+coalesce(0.9/(12+p.history_pos),0)
                   +coalesce(0.10/(1+seen_age),0)+coalesce(0.095/(1+favorite_age/3),0) AS retrieve_score
            FROM pooled p JOIN queries q USING(request_id) JOIN segment_pop i ON p.item_id=i.item_id
            LEFT JOIN user_events e ON e.user_id=q.user_id AND e.item_id=p.item_id
            LEFT JOIN neighbors n ON n.seed=q.anchor_item_id AND n.item_id=p.item_id
            WHERE p.item_id<>q.anchor_item_id AND NOT coalesce(e.contacted,false)
                {"AND i.microcat_id=q.microcat_id AND i.region_id=q.region_id" if protected else ""}
        )
        SELECT *,row_number() OVER (w ORDER BY {"added," if protected else ""} retrieve_score DESC,pop DESC,item_id) AS retrieve_pos,
                 ln(1+pop)-max(ln(1+pop)) OVER w AS relative_pop,
                 neighbor_score/nullif(max(neighbor_score) OVER w,0) AS relative_neighbor
        FROM scored WINDOW w AS (PARTITION BY request_id)
    """,
    )
    feature_rows = f"SELECT * FROM retrieval_positions WHERE retrieve_pos<={limit}"
    if protected:
        feature_rows = f"""
            SELECT *,row_number() OVER (PARTITION BY request_id ORDER BY
                CASE WHEN NOT added AND retrieve_pos<=200 THEN 0 WHEN base_pos IS NOT NULL THEN 1
                     WHEN graph_pos<=32 THEN 2 ELSE 3 END,
                CASE WHEN NOT added AND retrieve_pos<=200 THEN retrieve_pos
                     WHEN base_pos IS NOT NULL THEN base_pos WHEN graph_pos<=32 THEN graph_pos
                     ELSE retrieve_pos END,item_id) AS pool_pos
            FROM retrieval_positions r
            LEFT JOIN protected_base b USING(request_id,item_id)
            LEFT JOIN graph_tail g USING(request_id,item_id)
            WHERE NOT added OR base_pos IS NOT NULL OR graph_pos<=32
            QUALIFY pool_pos<={limit}
        """
    elif training:
        feature_rows = f"""
            SELECT p.* FROM ({feature_rows}) p
            SEMI JOIN (SELECT l.request_id FROM labels l JOIN retrieval_positions r USING(request_id,item_id)
                       WHERE r.retrieve_pos<={limit}) matched USING(request_id)
            LEFT JOIN labels l USING(request_id,item_id)
            QUALIFY l.item_id IS NOT NULL OR p.retrieve_pos<=32 OR
                row_number() OVER (PARTITION BY p.request_id ORDER BY hash(p.request_id,p.item_id),p.item_id)<=32
        """
    elif extra:
        feature_rows = """
            SELECT r.* FROM retrieval_positions r
            SEMI JOIN extra_candidates p USING(request_id,item_id)
        """
    candidate_features(db, cutoff, feature_rows, "features", protected)
    if keep_context:
        return
    for relation in (
        "pooled",
        "neighbors",
        "history_neighbors",
        "direct",
        "history_seeds",
        "user_stats",
        "user_segments",
        "user_places",
        "request_history",
        "segment_counts",
    ):
        db.execute(f"DROP TABLE {relation}")


def candidate_features(db, cutoff, feature_rows, table, protected):
    stage(
        db,
        table,
        f"""
            SELECT {"p.*" if protected else "p.* EXCLUDE(added)"},i.item_views,i.item_favorites,i.item_contacts,i.item_users,
                   i.item_day,i.item_three_days,({cutoff}-i.item_first)/{DAY}.0 AS item_first_age,
                   ({cutoff}-i.item_last)/{DAY}.0 AS item_last_age,
                   (i.item_contacts+1.0)/(i.item_users+50) AS item_conversion,
                   (i.item_favorites+1.0)/(i.item_users+30) AS item_favorite_rate,
                   (i.item_day+1.0)/(i.item_three_days+3) AS item_trend,
                   ln(1+i.pop)-ln(1+coalesce(a.pop,0)) AS relative_anchor_pop,
                   item_conversion-(a.item_contacts+1.0)/(a.item_users+50) AS conversion_difference,
                   coalesce(i.location_id=q.location_id,false)::INT AS same_location,s.segment_size,
                   u.user_pairs,u.user_views,u.user_favorites,u.user_contacts,
                   us.user_segment_pairs,up.user_location_pairs,
                   up.user_location_pairs/nullif(us.user_segment_pairs,0) AS location_affinity,
                   ({cutoff}-e.last_view)/{DAY}.0 AS view_age,
                   ({cutoff}-e.first_seen)/{DAY}.0 AS first_age,e.views,e.favorites,e.user_item_events,
                   e.last_event_type,coalesce(e.first_seen<=q.anchor_view_offset_us,false)::INT AS observed_before_anchor,
                   (q.anchor_view_offset_us-e.last_seen)/{DAY}.0 AS anchor_gap,
                   (e.last_view-e.first_seen)/{DAY}.0 AS view_span,
                   ({cutoff}-q.anchor_view_offset_us)/{DAY}.0 AS anchor_age,
                   (us.latest_segment_view-e.last_view)/{DAY}.0 AS close_to_latest_view,
                   n.support AS anchor_support,n.view_contact AS anchor_contact_edges,
                   n.favorite_contact AS anchor_fav_edges,n.transition_rate,h.history_similarity,
                   (p.reg_pos IS NOT NULL)::INT+(p.local_pos IS NOT NULL)::INT+
                   (p.anchor_pos IS NOT NULL)::INT+(p.history_pos IS NOT NULL)::INT+
                   (p.direct_pos IS NOT NULL)::INT AS sources
            FROM ({feature_rows}) p JOIN queries q USING (request_id)
            JOIN segment_pop i ON p.item_id=i.item_id
            JOIN segment_counts s ON s.microcat_id=q.microcat_id AND s.region_id=q.region_id
            LEFT JOIN segment_pop a ON a.item_id=q.anchor_item_id
            LEFT JOIN user_events e ON e.user_id=q.user_id AND e.item_id=p.item_id
            LEFT JOIN user_stats u ON u.user_id=q.user_id
            LEFT JOIN user_segments us ON us.user_id=q.user_id AND us.microcat_id=q.microcat_id AND us.region_id=q.region_id
            LEFT JOIN user_places up ON up.user_id=q.user_id AND up.microcat_id=q.microcat_id AND up.region_id=q.region_id
                AND up.location_id=i.location_id
            LEFT JOIN neighbors n ON n.seed=q.anchor_item_id AND n.item_id=p.item_id
            LEFT JOIN history_neighbors h ON h.request_id=p.request_id AND h.item_id=p.item_id
    """,
    )
