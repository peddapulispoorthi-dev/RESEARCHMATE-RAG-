
import sqlite3
import hashlib
import secrets

DB_NAME = "researchmate.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        600000,
    ).hex()

    return salt, password_hash


def verify_password(password, salt, stored_hash):
    _, password_hash = hash_password(password, salt)
    return secrets.compare_digest(password_hash, stored_hash)


def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            pdf_name TEXT,
            pdf_path TEXT,
            user_id TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    cursor.execute("PRAGMA table_info(conversations)")
    columns = [column[1] for column in cursor.fetchall()]

    if "pdf_path" not in columns:
        cursor.execute(
            "ALTER TABLE conversations ADD COLUMN pdf_path TEXT"
        )

    if "user_id" not in columns:
        cursor.execute(
            "ALTER TABLE conversations ADD COLUMN user_id TEXT"
        )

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


def register_user(user_id, name, email, password):

    salt, password_hash = hash_password(password)

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("""
            INSERT INTO users (id, name, email, password_hash, salt)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, name, email.lower().strip(), password_hash, salt))

        conn.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        conn.close()


def authenticate_user(email, password):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name, email, password_hash, salt
        FROM users
        WHERE email = ?
    """, (email.lower().strip(),))

    user = cursor.fetchone()
    conn.close()

    if user is None:
        return None

    user_id, name, email, stored_hash, salt = user

    if verify_password(password, salt, stored_hash):
        return {
            "id": user_id,
            "name": name,
            "email": email,
        }

    return None


def save_conversation(
    chat_id,
    title,
    pdf_name=None,
    pdf_path=None,
    user_id=None,
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO conversations
            (id, title, pdf_name, pdf_path, user_id)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            pdf_name = excluded.pdf_name,
            pdf_path = excluded.pdf_path
    """, (chat_id, title, pdf_name, pdf_path, user_id))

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


def get_conversations(user_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, title, pdf_name, pdf_path
        FROM conversations
        WHERE user_id = ?
        ORDER BY created_at DESC
    """, (user_id,))

    conversations = cursor.fetchall()
    conn.close()

    return conversations


def get_messages(chat_id, user_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT m.role, m.content, m.sources
        FROM messages m
        JOIN conversations c ON c.id = m.conversation_id
        WHERE m.conversation_id = ? AND c.user_id = ?
        ORDER BY m.id ASC
    """, (chat_id, user_id))

    messages = cursor.fetchall()
    conn.close()

    return messages


def delete_conversation(chat_id, user_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM conversations
        WHERE id = ? AND user_id = ?
    """, (chat_id, user_id))

    conn.commit()
    conn.close()
