def sorted_scores(source):
    return f"""
        SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id ORDER BY score DESC,item_id) AS pos
        FROM ({source})
    """


def fusion(sources):
    rows = " UNION ALL ".join(
        f"SELECT request_id,item_id,{weight}/(10+pos) AS score FROM ({source})"
        for source, weight in sources
    )
    return sorted_scores(
        f"SELECT request_id,item_id,sum(score) AS score FROM ({rows}) GROUP BY request_id,item_id"
    )
