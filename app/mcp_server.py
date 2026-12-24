"""Read-only MCP server: lets an MCP client such as Claude Desktop use the hospital's public tools.

There is no sign-in here, so every call runs as a visitor and nothing can change data.
Run with: python -m app.mcp_server
"""
import json
import sys
from contextlib import redirect_stdout
from datetime import date

from mcp.server.fastmcp import FastMCP

from .db import get_conn
from .retrieval.search import hybrid_search
from .tools import hospital
from .tools.auth import Caller

mcp = FastMCP("hospital")


def _run(tool, **kwargs):
    with get_conn() as conn:
        data = tool(conn, Caller(), **kwargs)  # Caller() is a visitor
    return json.loads(json.dumps(data, default=str))


@mcp.tool()
def find_doctors(specialty: str = "", name: str = "") -> list:
    """Find doctors by specialization or department, and/or by part of their name."""
    return _run(hospital.find_doctors, specialty=specialty or None, name=name or None)


@mcp.tool()
def get_doctor_profile(doctor_id: int) -> dict:
    """One doctor's qualifications, experience and biography."""
    return _run(hospital.get_doctor_profile, doctor_id=doctor_id)


@mcp.tool()
def check_slots(doctor_id: int, day: str) -> dict:
    """A doctor's free appointment times on one date, written like 2026-12-28."""
    return _run(hospital.check_slots, doctor_id=doctor_id, day=date.fromisoformat(day))


@mcp.tool()
def search_handbook(question: str) -> list:
    """Search the patient handbook (visiting hours, fees, admission rules). Returns passages with pages."""
    with redirect_stdout(sys.stderr):  # stdout carries the MCP messages, so nothing else may print there
        chunks = hybrid_search(question, limit=4)
    return [{"page": c["page"], "text": c["content"]} for c in chunks]


if __name__ == "__main__":
    mcp.run("stdio")
