
import sqlite3

DB_NAME = "researchmate.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            pdf_name TEXT,
            pdf_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Upgrade existing databases without deleting old conversations
    cursor.execute("PRAGMA table_info(conversations)")
    columns = [column[1] for column in cursor.fetchall()]

    if "pdf_path" not in columns:
        cursor.execute("""
            ALTER TABLE conversations
            ADD COLUMN pdf_path TEXT
        """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()


def save_conversation(chat_id, title, pdf_name=None, pdf_path=None):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO conversations (id, title, pdf_name, pdf_path)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            pdf_name = excluded.pdf_name,
            pdf_path = excluded.pdf_path
    """, (chat_id, title, pdf_name, pdf_path))

    conn.commit()
    conn.close()


def save_message(chat_id, role, content, sources=""):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO messages
        (conversation_id, role, content, sources)
        VALUES (?, ?, ?, ?)
    """, (chat_id, role, content, sources))

    conn.commit()
    conn.close()


def get_conversations():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, title, pdf_name, pdf_path
        FROM conversations
        ORDER BY created_at DESC
    """)

    conversations = cursor.fetchall()
    conn.close()

    return conversations


def get_messages(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT role, content, sources
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id ASC
    """, (chat_id,))

    messages = cursor.fetchall()
    conn.close()

    return messages


def delete_conversation(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM messages
        WHERE conversation_id = ?
    """, (chat_id,))

    cursor.execute("""
        DELETE FROM conversations
        WHERE id = ?
    """, (chat_id,))

    conn.commit()
    conn.close()
