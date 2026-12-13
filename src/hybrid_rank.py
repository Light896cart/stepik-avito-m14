import json
from pipeline import sql_path
import numpy as np


def relation(path):
    return f"read_parquet({sql_path(path)})"


def column_sql(columns):
    return ", ".join(
        f"coalesce({name}::FLOAT,'NaN'::FLOAT) AS {name}" for name in columns
    )


def matrix(data, columns):
    return np.column_stack([data[name] for name in columns])


def manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))
