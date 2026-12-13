import argparse
import csv
import gzip
from pathlib import Path

from m11 import digest
from reproduce import OFFICIAL_SHA256, write_rows


def read(stream):
    rows = csv.reader(stream)
    if next(rows, []) != ["request_id", "item_ids"]:
        raise ValueError("unexpected CSV header")
    values = {}
    for request, items in rows:
        if request in values:
            raise ValueError(f"duplicate request: {request}")
        values[request] = items
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Build the extended export with M14 for the scored cohort."
    )
    parser.add_argument(
        "--fallback",
        type=Path,
        required=True,
        help="frozen M10 extended predictions in .csv.gz",
    )
    parser.add_argument("--official", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("reproduced/answer_extra.csv")
    )
    args = parser.parse_args()
    if digest(args.official) != OFFICIAL_SHA256:
        raise ValueError(
            "official predictions do not match the recorded M14 submission"
        )
    with args.official.open(encoding="utf-8", newline="") as stream:
        official = read(stream)
    with gzip.open(args.fallback, "rt", encoding="utf-8", newline="") as stream:
        extended = read(stream)
    if len(extended) != 539_098 or not official.keys() <= extended.keys():
        raise ValueError("unexpected extended cohort")
    extended.update(official)
    write_rows(args.output, sorted(extended.items()))
    print(f"{args.output}: {len(extended)} requests, SHA-256 {digest(args.output)}")


if __name__ == "__main__":
    main()
