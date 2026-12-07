import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "face_recognition.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_code TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                source_filename TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (person_id)
                    REFERENCES persons(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id
            ON face_embeddings(person_id);
            """
        )


def create_person(person_code: str, name: str, embeddings: list[dict]) -> int:
    if not person_code.strip():
        raise ValueError("Person ID cannot be empty.")

    if not name.strip():
        raise ValueError("Person name cannot be empty.")

    if not embeddings:
        raise ValueError("At least one face embedding is required.")

    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO persons (person_code, name) VALUES (?, ?)",
            (person_code.strip(), name.strip()),
        )
        person_id = cursor.lastrowid

        for item in embeddings:
            embedding = item["embedding"]

            if len(embedding) != 512:
                raise ValueError("Each face embedding must contain 512 values.")

            connection.execute(
                """
                INSERT INTO face_embeddings
                    (person_id, embedding, source_filename)
                VALUES (?, ?, ?)
                """,
                (
                    person_id,
                    json.dumps(embedding),
                    item.get("filename"),
                ),
            )

        return person_id


def get_all_enrolled_embeddings() -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                p.id AS person_id,
                p.person_code,
                p.name,
                e.id AS embedding_id,
                e.embedding,
                e.source_filename
            FROM persons p
            JOIN face_embeddings e ON e.person_id = p.id
            ORDER BY p.id, e.id
            """
        ).fetchall()

    return [
        {
            "person_id": row["person_id"],
            "person_code": row["person_code"],
            "name": row["name"],
            "embedding_id": row["embedding_id"],
            "embedding": json.loads(row["embedding"]),
            "source_filename": row["source_filename"],
        }
        for row in rows
    ]


def get_person_count() -> int:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total FROM persons"
        ).fetchone()
        return row["total"]
