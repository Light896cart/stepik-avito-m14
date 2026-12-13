from pipeline import sql_path


def save_table(db, sql, path):
    part = path.with_suffix(".part")
    db.execute(f"COPY ({sql}) TO {sql_path(part)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    part.replace(path)
