import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from pipeline import connect, load_inputs, sql_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("answer", type=Path, nargs="?", default=Path("answer.csv"))
    args = parser.parse_args()
    counts = Counter()
    request_ids = set()
    with args.answer.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError("unexpected CSV header")
        for request_id, raw in reader:
            ids = [int(value) for value in raw.split()]
            if (
                raw != " ".join(map(str, ids))
                or len(ids) != len(set(ids))
                or len(ids) > 10
            ):
                raise ValueError(f"invalid item list for {request_id}")
            if not request_id or request_id in request_ids:
                raise ValueError(
                    f"invalid or duplicate request identifier {request_id!r}"
                )
            request_ids.add(request_id)
            counts[len(ids)] += 1
    with connect(Path("artifacts/verify")) as db:
        load_inputs(db, args.data, args.requests)
        expected = {
            row[0] for row in db.execute("SELECT request_id FROM requests").fetchall()
        }
        if request_ids != expected:
            raise ValueError(
                f"missing requests: {len(expected - request_ids)}; "
                f"unexpected requests: {len(request_ids - expected)}"
            )
        db.execute(f"""
            CREATE TEMP TABLE answer AS
            SELECT request_id, CASE WHEN coalesce(item_ids, '') = '' THEN []
                                    ELSE string_split(item_ids, ' ')::BIGINT[] END AS ids
            FROM read_csv({sql_path(args.answer)}, header = true, auto_detect = false,
                          delim = ',', quote = '"', escape = '"',
                          columns = {{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
        """)
        db.execute("""
            CREATE TEMP TABLE recommendations AS
            SELECT q.user_id, q.anchor_item_id, a.request_id, unnest(a.ids) AS item_id
            FROM answer a JOIN requests q USING (request_id)
        """)
        invalid = db.execute("""
            SELECT count(*)
            FROM recommendations r
            LEFT JOIN catalog i ON i.item_id = r.item_id
            LEFT JOIN catalog a ON a.item_id = r.anchor_item_id
            WHERE r.item_id = r.anchor_item_id OR i.item_id IS NULL OR a.item_id IS NULL
               OR (i.microcat_id = a.microcat_id AND i.region_id = a.region_id) IS DISTINCT FROM true
        """).fetchone()[0]
        contacted = db.execute("""
            SELECT count(*) FROM recommendations r SEMI JOIN (
                SELECT user_id, item_id FROM history
                WHERE event_type = 'first_text_message' AND event_time_offset_us < 0
            ) h USING (user_id, item_id)
        """).fetchone()[0]
        if invalid or contacted:
            raise ValueError(
                f"invalid recommendations: {invalid}; previously contacted: {contacted}"
            )
        if sum(counts.values()) != counts[10]:
            underfilled = db.execute("""
                WITH short AS (
                    SELECT q.*, a.ids, i.microcat_id, i.region_id
                    FROM answer a JOIN requests q USING (request_id)
                    LEFT JOIN catalog i ON i.item_id = q.anchor_item_id
                    WHERE len(a.ids) < 10
                ), contacts AS (
                    SELECT h.user_id, h.item_id FROM history h
                    SEMI JOIN (SELECT DISTINCT user_id FROM short) USING (user_id)
                    WHERE h.event_time_offset_us < 0 AND h.event_type = 'first_text_message'
                )
                SELECT count(*) FROM short s JOIN catalog i USING (microcat_id, region_id)
                ANTI JOIN contacts c ON c.user_id = s.user_id AND c.item_id = i.item_id
                WHERE i.item_id <> s.anchor_item_id AND NOT list_contains(s.ids, i.item_id)
            """).fetchone()[0]
            if underfilled:
                raise ValueError(
                    f"short lists missed {underfilled} eligible recommendations"
                )
    size = args.answer.stat().st_size
    if args.requests == "requests.parquet" and size > 5_000_000:
        raise ValueError(f"submission exceeds 5 MB: {size} bytes")
    print(
        json.dumps(
            {
                "requests": len(request_ids),
                "length_histogram": dict(sorted(counts.items())),
                "invalid": invalid,
                "contacted": contacted,
                "bytes": size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
