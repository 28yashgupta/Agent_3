import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Any

DB_PATH = "recommendations_history.db"


# ==========================================
# CONNECTION & INIT
# ==========================================

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recommendation_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            processed_at    TEXT DEFAULT (datetime('now', 'localtime')),
            file_name       TEXT,
            total_employees INTEGER DEFAULT 0,
            output_filename TEXT,
            status          TEXT DEFAULT 'success'
        )
    """)

    conn.commit()
    conn.close()


# ==========================================
# WRITE
# ==========================================

def save_result(
    file_name: str,
    total_employees: int,
    output_filename: str,
    status: str = "success"
) -> int:
    """Insert one run record and return its new row id."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO recommendation_history (
            file_name,
            total_employees,
            output_filename,
            status
        ) VALUES (?, ?, ?, ?)
    """, (
        file_name,
        total_employees,
        output_filename,
        status
    ))

    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id


# ==========================================
# READ
# ==========================================

def get_history(limit: int = 200) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM recommendation_history
        ORDER BY processed_at DESC, id DESC
        LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


# ==========================================
# DELETE
# ==========================================

def clear_history() -> None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM recommendation_history")
    conn.commit()
    conn.close()
