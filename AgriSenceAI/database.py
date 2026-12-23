# database.py - SQLite storage for AgriSenceAI prediction history and chat history
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The path can be overridden (used by the automated tests).
DB_PATH = os.environ.get("AGRISENSE_DB_PATH") or os.path.join(BASE_DIR, "predictions.db")

_initialised = set()
MAX_CHAT_MESSAGES_PER_CHAT = 100


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _connection():
    conn = get_db_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create tables if needed. The predictions table is unchanged from earlier versions,
    so an existing predictions.db keeps working."""
    if DB_PATH in _initialised and os.path.exists(DB_PATH):
        return
    with _connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                date_str TEXT NOT NULL,
                time_str TEXT NOT NULL,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                primary_crop TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_predictions_json TEXT NOT NULL,
                soil_analysis_json TEXT NOT NULL,
                climate_analysis_json TEXT NOT NULL,
                field_summary_json TEXT NOT NULL,
                explanation TEXT NOT NULL
            )
        """)
        # Chat history lives here (not in the cookie) so the Flask session stays small.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                sender TEXT NOT NULL,
                text TEXT NOT NULL,
                created TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_id ON chat_messages (chat_id, id)")
    _initialised.add(DB_PATH)


def _row_to_prediction(r):
    return {
        "id": r["id"],
        "date_str": r["date_str"],
        "time_str": r["time_str"],
        "nitrogen": r["nitrogen"],
        "phosphorus": r["phosphorus"],
        "potassium": r["potassium"],
        "temperature": r["temperature"],
        "humidity": r["humidity"],
        "ph": r["ph"],
        "rainfall": r["rainfall"],
        "primary_crop": r["primary_crop"],
        "confidence": r["confidence"],
        "top_predictions": json.loads(r["top_predictions_json"]),
        "soil_analysis": json.loads(r["soil_analysis_json"]),
        "climate_analysis": json.loads(r["climate_analysis_json"]),
        "field_summary": json.loads(r["field_summary_json"]),
        "explanation": r["explanation"],
    }


def save_prediction(user_inputs, primary_crop, confidence, top_predictions, soil_analysis,
                    climate_analysis, field_summary, explanation):
    init_db()
    now = datetime.now()
    with _connection() as conn:
        cur = conn.execute("""
            INSERT INTO predictions (
                timestamp, date_str, time_str,
                nitrogen, phosphorus, potassium,
                temperature, humidity, ph, rainfall,
                primary_crop, confidence,
                top_predictions_json, soil_analysis_json,
                climate_analysis_json, field_summary_json, explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now.isoformat(), now.strftime("%d %b %Y"), now.strftime("%I:%M %p"),
            user_inputs["N"], user_inputs["P"], user_inputs["K"],
            user_inputs["temperature"], user_inputs["humidity"], user_inputs["ph"], user_inputs["rainfall"],
            primary_crop, confidence,
            json.dumps(top_predictions), json.dumps(soil_analysis),
            json.dumps(climate_analysis), json.dumps(field_summary), explanation,
        ))
        return cur.lastrowid


def get_all_predictions():
    init_db()
    with _connection() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return [_row_to_prediction(r) for r in rows]


def get_latest_prediction():
    init_db()
    with _connection() as conn:
        r = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
    return _row_to_prediction(r) if r else None


def get_prediction_by_id(pred_id):
    init_db()
    with _connection() as conn:
        r = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    return _row_to_prediction(r) if r else None


def clear_all_predictions():
    init_db()
    with _connection() as conn:
        conn.execute("DELETE FROM predictions")


# ---------------------------------------------------------------- chat history
def add_chat_message(chat_id, sender, text):
    init_db()
    with _connection() as conn:
        conn.execute("INSERT INTO chat_messages (chat_id, sender, text, created) VALUES (?, ?, ?, ?)",
                     (chat_id, sender, text, datetime.now().isoformat()))
        conn.execute("""
            DELETE FROM chat_messages WHERE chat_id = ? AND id NOT IN (
                SELECT id FROM chat_messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?)
        """, (chat_id, chat_id, MAX_CHAT_MESSAGES_PER_CHAT))


def get_chat_history(chat_id, limit=20):
    init_db()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT sender, text FROM chat_messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, limit)).fetchall()
    return [{"sender": r["sender"], "text": r["text"]} for r in reversed(rows)]


def clear_chat(chat_id):
    init_db()
    with _connection() as conn:
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))


if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)
