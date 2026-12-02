import json
import uuid
from contextlib import closing
from datetime import datetime
from typing import Dict, Any, List, Tuple

import psycopg2

from src.core.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASS,
)

def get_db_connection():
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS
    )

def save_ocr_document(pdf_name: str, ocr_results: list) -> str:
    doc_id = str(uuid.uuid4())
    created_at = datetime.utcnow()

    with closing(get_db_connection()) as conn, conn, conn.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO history (id, doc_id, doc_name, ocr_results, created_at)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                str(uuid.uuid4()),
                doc_id,
                pdf_name,
                json.dumps(ocr_results),
                created_at
            )
        )

    return doc_id

def get_all_documents() -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Fetches all documents from the database."""
    with closing(get_db_connection()) as conn, conn, conn.cursor() as cursor:
        cursor.execute("SELECT doc_name, ocr_results FROM history")
        return cursor.fetchall()
