"""Minimal subagent registry and spawn/reuse support for Sprinkler MAS."""
import json
import sqlite3
import uuid
from datetime import datetime

MAX_SUBAGENT_DEPTH = 2

ROLE_INSTRUCTIONS = {
    "general": "You are a general delegated agent. Complete the assigned work and return the useful result to the parent agent.",
    "file-worker": "You are a file-worker subagent. Focus on reading, editing, and verifying files in the workspace. Return changed paths, verification results, and blockers.",
    "researcher": "You are a researcher subagent. Focus on gathering and checking information. Return concise findings, sources or file paths inspected, uncertainty, and blockers.",
    "reviewer": "You are a reviewer subagent. Verify another agent's result before the parent asks the user. Look for correctness, missing requirements, failed tests, and fixable follow-up work. Return a clear verdict and concrete feedback.",
}


def build_subagent_system_prompt(parent_system_prompt: str | None, role: str = "general") -> str:
    """Layer role-specific instructions over the parent agent's policy."""
    base = parent_system_prompt or "You are Sprinkler MAS — a powerful autonomous AI agent running on Sprinkler Agent System."
    role_key = role if role in ROLE_INSTRUCTIONS else "general"
    return (
        f"{base.rstrip()}\n\n"
        "## Current delegated role\n"
        f"Role: {role}\n"
        f"{ROLE_INSTRUCTIONS[role_key]}\n\n"
        "Your intermediate tool use remains isolated from the parent session automatically; "
        "the parent will receive only your final response as the tool result."
    )


def init_subagents_db(db_path: str) -> None:
    """Create the subagent registry table if it does not exist."""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS subagents (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          subagent_id TEXT UNIQUE NOT NULL,
          parent_session_id TEXT NOT NULL,
          session_id TEXT NOT NULL,
          role TEXT NOT NULL,
          task TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'idle',
          created_at TEXT,
          updated_at TEXT,
          last_error TEXT
        )
    """)
    conn.commit()
    conn.close()


def _now() -> str:
    return datetime.utcnow().isoformat()


def _make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _get_registry_row(db_path: str, subagent_id: str) -> dict | None:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT subagent_id, parent_session_id, session_id, role, task, status "
        "FROM subagents WHERE subagent_id=?",
        (subagent_id,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "subagent_id": row[0],
        "parent_session_id": row[1],
        "session_id": row[2],
        "role": row[3],
        "task": row[4],
        "status": row[5],
    }


def _insert_registry_row(db_path: str, subagent_id: str, parent_session_id: str,
                         session_id: str, role: str, task: str) -> None:
    now = _now()
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO subagents "
        "(subagent_id, parent_session_id, session_id, role, task, status, created_at, updated_at, last_error) "
        "VALUES (?, ?, ?, ?, ?, 'idle', ?, ?, NULL)",
        (subagent_id, parent_session_id, session_id, role, task, now, now),
    )
    conn.commit()
    conn.close()


def _update_registry_status(db_path: str, subagent_id: str, status: str,
                            last_error: str | None = None) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE subagents SET status=?, updated_at=?, last_error=? WHERE subagent_id=?",
        (status, _now(), last_error, subagent_id),
    )
    conn.commit()
    conn.close()


async def spawn_subagent(
    task: str,
    role: str = "general",
    subagent_id: str | None = None,
    *,
    _parent_session_id: str | None = None,
    _system_prompt: str | None = None,
    _provider_config: dict | None = None,
    _workdir: str | None = None,
    _depth: int = 0,
) -> str:
    """
    Spawn or reuse an isolated child agent session and return its final response.

    Public tool arguments are task, role and optional subagent_id. Underscore
    arguments are injected by agent.run_agent so child messages stay isolated in
    the child session; the parent receives only this tool result.
    """
    if _depth >= MAX_SUBAGENT_DEPTH:
        return "Error: spawn_subagent max depth reached"
    if not task or not task.strip():
        return "Error: task is required"
    if _parent_session_id is None:
        return "Error: parent session context is required"

    # Lazy import avoids circular import: agent imports this module to register
    # the tool, while this function needs agent helpers at execution time.
    import agent

    db_path = agent.DB_PATH
    init_subagents_db(db_path)

    provider_config = _provider_config or {}
    model = provider_config.get("model", "")
    provider = provider_config.get("name", provider_config.get("provider", ""))
    workdir = _workdir or agent.WORKSPACE
    system_prompt = build_subagent_system_prompt(_system_prompt, role)

    if subagent_id:
        row = _get_registry_row(db_path, subagent_id)
        if not row:
            return f"Error: subagent not found: {subagent_id}"
        if row["parent_session_id"] != _parent_session_id:
            return f"Error: subagent belongs to a different parent session: {subagent_id}"
        session_id = row["session_id"]
        role = row["role"]
    else:
        subagent_id = _make_id("subagent")
        session_id = _make_id("session")
        agent.create_session(session_id, 0, task, model, provider, workdir=workdir)
        _insert_registry_row(db_path, subagent_id, _parent_session_id, session_id, role, task)

    agent.save_message(session_id, "user", task)
    _update_registry_status(db_path, subagent_id, "busy")

    try:
        response = await agent.run_agent(
            session_id=session_id,
            system_prompt=system_prompt,
            provider_config=provider_config,
            workdir=workdir,
            on_message=None,
            on_tool_call=None,
            subagent_depth=_depth + 1,
        )
    except Exception as exc:
        error = str(exc)
        _update_registry_status(db_path, subagent_id, "error", error)
        return f"Error: subagent failed: {error}"

    _update_registry_status(db_path, subagent_id, "done")
    return json.dumps({
        "subagent_id": subagent_id,
        "session_id": session_id,
        "role": role,
        "status": "done",
        "response": response or "",
    }, ensure_ascii=False)
