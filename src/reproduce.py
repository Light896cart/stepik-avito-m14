import argparse
import csv
from pathlib import Path

from hybrid_rank import relation
from m11 import digest
from m12_metrics import fusion, sorted_scores
from pipeline import connect

OFFICIAL_SHA256 = "5765fa8b4029ced59fccf3dc5e58c2b7bfbc7ea66f5264f83fd55f5302bf0779"
REQUESTS = 31_038
SHARDS = 8
COMPONENTS = ("neural_scores.parquet", "lambdarank_scores.parquet")


def write_rows(destination, rows):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("request_id", "item_ids"))
        writer.writerows(rows)


def fuse_shard(db, shard):
    routes = []
    for name in COMPONENTS:
        scores = relation(shard / name)
        total, unique, finite = db.execute(f"""
            SELECT count(*), count(DISTINCT (request_id,item_id)),
                   count(*) FILTER(WHERE isfinite(score))
            FROM {scores}
        """).fetchone()
        if total == 0 or total != unique or total != finite:
            raise ValueError(f"{shard / name}: missing, duplicate or nonfinite scores")
        routes.append(scores)
    difference = db.execute(f"""
        SELECT count(*) FROM {routes[0]} l FULL JOIN {routes[1]} r
            USING(request_id,item_id) WHERE l.item_id IS NULL OR r.item_id IS NULL
    """).fetchone()[0]
    if difference:
        raise ValueError(f"{shard}: ranking branches have different candidates")
    # Rank each component first. The same item-ID tie-break applies after RRF.
    combined = fusion([(sorted_scores(f"FROM {path}"), 0.5) for path in routes])
    return db.execute(f"""
        SELECT request_id,string_agg(item_id::VARCHAR,' ' ORDER BY pos)
        FROM ({combined}) WHERE pos<=10 GROUP BY request_id
    """).fetchall()


def reproduce(scores, output, work):
    results = {}
    with connect(work) as db:
        for i in range(SHARDS):
            for request, items in fuse_shard(db, scores / f"shard-{i:02}"):
                if request in results:
                    raise ValueError(f"request is repeated across shards: {request}")
                results[request] = items
    if len(results) != REQUESTS:
        raise ValueError(f"unexpected number of requests: {len(results)}")
    proposed = output.with_suffix(output.suffix + ".part")
    write_rows(proposed, sorted(results.items()))
    checksum = digest(proposed)
    if checksum != OFFICIAL_SHA256:
        raise ValueError(f"{proposed}: generated SHA-256 differs ({checksum})")
    proposed.replace(output)
    print(f"{output}: {len(results)} requests, SHA-256 {checksum}")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the exact Stepik submission from component scores."
    )
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    parser.add_argument("--output", type=Path, default=Path("reproduced/answer.csv"))
    parser.add_argument("--work", type=Path, default=Path("work/reproduce"))
    args = parser.parse_args()
    reproduce(args.scores, args.output, args.work)


if __name__ == "__main__":
    main()
