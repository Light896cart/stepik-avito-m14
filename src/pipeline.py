from os import environ
from pathlib import Path
import duckdb


DAY = 86_400_000_000


def sql_path(path):
    return "'" + Path(path).resolve().as_posix().replace("'", "''") + "'"


def connect(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    threads = int(environ.get("STEPIK_DUCKDB_THREADS", "8"))
    memory = int(environ.get("STEPIK_DUCKDB_MEMORY_GIB", "12"))
    db.execute(f"SET threads = {threads}")
    db.execute(f"SET memory_limit = '{memory}GiB'")
    db.execute(f"SET temp_directory = {sql_path(work_dir / 'spill')}")
    db.execute("SET max_temp_directory_size = '22GiB'")
    db.execute("SET preserve_insertion_order = false")
    db.execute("SET enable_progress_bar = false")
    return db


def load_inputs(db, data, requests_file="requests.parquet"):
    for table, filename in (
        ("catalog", "catalog.parquet"),
        ("history", "history.parquet"),
        ("requests", requests_file),
    ):
        db.execute(
            f"CREATE VIEW {table} AS FROM read_parquet({sql_path(data / filename)})"
        )
