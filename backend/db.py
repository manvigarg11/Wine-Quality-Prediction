"""Local SQLite prediction records."""
from contextlib import contextmanager
from pathlib import Path
import json
import sqlite3


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                   features TEXT NOT NULL, label TEXT NOT NULL,
                   good_probability REAL NOT NULL, model_version TEXT NOT NULL
                )
            """)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def decode(self, row):
        result = dict(row)
        result["features"] = json.loads(result["features"])
        return result

    def insert_many(self, rows):
        with self.connect() as conn:
            result = []
            for row in rows:
                cursor = conn.execute(
                    "INSERT INTO predictions (features,label,good_probability,model_version) VALUES (?,?,?,?)",
                    (json.dumps(row["features"], allow_nan=False), row["label"],
                     row["good_probability"], row["model_version"])
                )
                result.append(self.decode(conn.execute(
                    "SELECT * FROM predictions WHERE id = ?", (cursor.lastrowid,)
                ).fetchone()))
            return result

    def list(self, limit=100, offset=0):
        with self.connect() as conn:
            return [self.decode(x) for x in conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)
            )]

    def count(self):
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    def delete(self, record_id):
        with self.connect() as conn:
            return conn.execute("DELETE FROM predictions WHERE id=?", (record_id,)).rowcount > 0
