"""Initialize the SQLite database from sql/schema.sql and populate processed datasets."""

from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
DB_PATH = PROJECT_ROOT / "data" / "smart_farm.db"
CROP_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "crop_recommendation_clean.csv"
YIELD_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "yield_clean.csv"

TABLES = [
    "farms",
    "soil_samples",
    "weather_logs",
    "crop_training_data",
    "historical_yields",
    "predictions",
]


def setup_database(
    db_path: Path = DB_PATH,
    schema_path: Path = SCHEMA_PATH,
    crop_csv: Path = CROP_CLEAN_PATH,
    yield_csv: Path = YIELD_CLEAN_PATH,
) -> dict[str, int]:
    """Create database tables from schema.sql, load processed CSVs, and return row counts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_path.read_text(encoding="utf-8")

    crop_df = pd.read_csv(crop_csv)
    yield_df = pd.read_csv(yield_csv)

    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)

        # Clear reference/training tables so re-running setup is idempotent
        conn.execute("DELETE FROM crop_training_data;")
        conn.execute("DELETE FROM historical_yields;")

        crop_df.to_sql("crop_training_data", conn, if_exists="append", index=False)
        yield_df.to_sql("historical_yields", conn, if_exists="append", index=False)
        conn.commit()

        row_counts: dict[str, int] = {}
        for table in TABLES:
            count = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
            row_counts[table] = int(count)

    return row_counts


if __name__ == "__main__":
    counts = setup_database()
    print(f"Database initialized at: {DB_PATH.relative_to(PROJECT_ROOT)}")
    print("Table row counts:")
    for table_name, count in counts.items():
        print(f"  {table_name}: {count}")
