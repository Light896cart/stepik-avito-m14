from hybrid_rank import relation
from pipeline import DAY


def graph_proposals(db, graph, cutoff):
    db.execute(f"""
        CREATE TEMP TABLE graph_tail AS
        WITH interests AS (
            SELECT q.request_id,q.user_id,q.anchor_item_id AS seed,1.0 AS weight FROM queries q
            UNION ALL
            SELECT request_id,user_id,item_id,0.65/(1+0.25*p) FROM (
                SELECT q.request_id,q.user_id,h.item_id,
                    row_number() OVER(PARTITION BY q.request_id
                        ORDER BY max(h.event_time_offset_us) DESC,h.item_id) AS p
                FROM queries q JOIN history h USING(user_id,microcat_id,region_id)
                WHERE h.event_time_offset_us>={cutoff - 7 * DAY} AND h.event_time_offset_us<{cutoff}
                    AND h.event_type IN ('view','favorite') AND h.item_id<>q.anchor_item_id
                GROUP BY q.request_id,q.user_id,h.item_id QUALIFY p<=5
            )
        ), scored AS (
            SELECT s.request_id,g.item_id,sum(s.weight*g.edge_score) AS score
            FROM interests s JOIN queries q USING(request_id,user_id)
            JOIN {relation(graph)} g USING(seed,microcat_id,region_id)
            JOIN items i ON i.item_id=g.item_id AND i.microcat_id=q.microcat_id AND i.region_id=q.region_id
            LEFT JOIN user_events e ON e.user_id=q.user_id AND e.item_id=g.item_id
            WHERE g.item_id<>q.anchor_item_id AND NOT coalesce(e.contacted,false)
            GROUP BY s.request_id,g.item_id
        )
        SELECT request_id,item_id,
            row_number() OVER(PARTITION BY request_id ORDER BY score DESC,item_id) AS graph_pos
        FROM scored QUALIFY graph_pos<=32
    """)
