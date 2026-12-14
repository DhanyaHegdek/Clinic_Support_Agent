import os

import psycopg


def get_conn():
    """Open a database connection. Use it as:  with get_conn() as conn: ..."""
    return psycopg.connect(os.environ["DATABASE_URL"])