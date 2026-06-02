"""
Sprinkler MAS — lightweight AI agent for Sprinkler Agent System
Proper tool-calling loop, multi-provider, Telegram interface
"""
import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

WORKSPACE = os.environ.get("WORKSPACE", "/workspace")
DB_PATH = os.environ.get("DB_PATH", "/data/sprinkler_mas.db")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8000"))
MAX_TURNS = int(os.environ.get("MAX_TURNS", "100"))
CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", "60000"))
AUTO_CONTINUE_TIMEOUT = int(os.environ.get("AUTO_CONTINUE_TIMEOUT", "60"))
AUDIT_DIR = os.environ.get("AUDIT_DIR", "/tmp/sprinkler-mas-workspace/audit")


def _redact_headers(headers: dict) -> dict:
    clean = dict(headers or {})
    auth = clean.get("Authorization")
    if auth:
        if auth.startswith("Bearer "):
            token = auth[len("Bearer "):]
            clean["Authorization"] = f"Bearer {token[:8]}...{token[-4:]}" if len(token) > 12 else "Bearer ***"
        else:
            clean["Authorization"] = "***"
    return clean


def write_api_audit(kind: str, payload: dict):
    """Persist raw-ish API requests/responses/errors for later debugging."""
    try:
        audit_dir = Path(AUDIT_DIR)
        audit_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S_%fZ")
        path = audit_dir / f"{ts}_{kind}_{uuid.uuid4().hex[:8]}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to write API audit: {e}")

# ─── Database ────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE,
            user_id INTEGER,
            task TEXT,
            status TEXT DEFAULT 'active',
            created_at TEXT,
            updated_at TEXT,
            model TEXT,
            provider TEXT,
            workdir TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            tool_calls TEXT,
            tool_call_id TEXT,
            tool_name TEXT,
            created_at TEXT
        )
    """)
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

def save_message(session_id: str, role: str, content: Any,
                 tool_calls=None, tool_call_id=None, tool_name=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, tool_name, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id, role,
        json.dumps(content) if not isinstance(content, str) else content,
        json.dumps(tool_calls) if tool_calls else None,
        tool_call_id, tool_name,
        datetime.utcnow().isoformat()
    ))
    conn.execute("UPDATE sessions SET updated_at=? WHERE session_id=?",
                 (datetime.utcnow().isoformat(), session_id))
    conn.commit()
    conn.close()

def load_messages(session_id: str) -> list:
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT role, content, tool_calls, tool_call_id, tool_name
        FROM messages WHERE session_id=? ORDER BY id
    """, (session_id,)).fetchall()
    conn.close()
    msgs = []
    for role, content, tool_calls_json, tool_call_id, tool_name in rows:
        msg = {"role": role}
        try:
            msg["content"] = json.loads(content)
        except Exception:
            msg["content"] = content
        if tool_calls_json:
            msg["tool_calls"] = json.loads(tool_calls_json)
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        # tool_name не передаём в API — только для внутреннего использования
        msgs.append(msg)
    return msgs

def create_session(session_id: str, user_id: int, task: str, model: str, provider: str, workdir: str = None):
    conn = sqlite3.connect(DB_PATH)
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT OR REPLACE INTO sessions (session_id, user_id, task, status, created_at, updated_at, model, provider, workdir)
        VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?)
    """, (session_id, user_id, task, now, now, model, provider, workdir or WORKSPACE))
    conn.commit()
    conn.close()

def get_active_session(user_id: int) -> Optional[dict]:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("""
        SELECT session_id, task, model, provider, updated_at, workdir
        FROM sessions WHERE user_id=? AND status='active'
        ORDER BY updated_at DESC LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()
    if row:
        return {"session_id": row[0], "task": row[1], "model": row[2],
                "provider": row[3], "updated_at": row[4], "workdir": row[5] or WORKSPACE}
    return None

def close_session(session_id: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE sessions SET status='done' WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()

# ─── Context management ──────────────────────────────────────────────────────

def estimate_tokens(messages: list) -> int:
    """Rough token estimate: 1 token ≈ 4 chars."""
    total = sum(len(json.dumps(m)) for m in messages)
    return total // 4

async def compress_messages(messages: list, provider_config: dict) -> str:
    """Summarize a list of messages into a compact text using the LLM."""
    if not messages:
        return ""

    # Build readable transcript
    lines = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content") or ""
        tool_calls = m.get("tool_calls")
        if role == "assistant" and tool_calls:
            names = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
            lines.append(f"[assistant called tools: {', '.join(names)}]")
            if content:
                lines.append(f"[assistant]: {content[:200]}")
        elif role == "tool":
            name = m.get("name", "tool")
            lines.append(f"[{name} result]: {str(content)[:300]}")
        elif role == "user":
            lines.append(f"[user]: {str(content)[:300]}")
        elif role == "assistant":
            lines.append(f"[assistant]: {str(content)[:300]}")

    transcript = "\n".join(lines)

    compress_prompt = [
        {
            "role": "system",
            "content": "You are a summarizer. Create a dense, factual summary preserving: "
                       "what was accomplished, key decisions, file paths, errors encountered, "
                       "and current state. Be extremely concise. Max 400 words."
        },
        {
            "role": "user",
            "content": f"Summarize this agent work session:\n\n{transcript}"
        }
    ]

    base_url = provider_config["base_url"].rstrip("/")
    api_key = provider_config.get("api_key", "")
    model = provider_config["model"]

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                json={"model": model, "messages": compress_prompt,
                      "max_tokens": 600, "stream": False},
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {api_key}"}
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"] or ""
    except Exception as e:
        logger.error(f"Compression failed: {e}")
        # Fallback: simple truncation summary
        return f"[Summary unavailable. Last known state: {transcript[-500:]}]"


async def manage_context(messages: list, system_prompt: str,
                         provider_config: dict,
                         max_tokens: int = CONTEXT_WINDOW) -> list:
    """
    Smart context management with hierarchical compression.

    Strategy:
    - Keep last PROTECT_LAST messages always (recent tool calls need context)
    - If total > 80% of limit: compress oldest chunk into summary
    - Replace compressed chunk with single summary message
    - Repeat until fits
    """
    PROTECT_LAST = 20      # Never compress last N messages
    COMPRESS_CHUNK = 30    # Compress this many messages at once
    THRESHOLD = 0.80       # Compress when above this % of limit
    system_tokens = len(system_prompt) // 4
    available = max_tokens - system_tokens - 1000

    total_tokens = estimate_tokens(messages)

    if total_tokens <= available * THRESHOLD:
        logger.info(f"Context OK: ~{total_tokens} tokens ({len(messages)} messages)")
        return messages

    logger.info(f"Context compression needed: ~{total_tokens} tokens, {len(messages)} messages")

    compressed_messages = list(messages)

    # Keep compressing until we fit
    iteration = 0
    while estimate_tokens(compressed_messages) > available * THRESHOLD and iteration < 5:
        iteration += 1

        # Don't compress if too few messages
        if len(compressed_messages) <= PROTECT_LAST + 5:
            logger.warning("Context still large but not enough messages to compress further")
            break

        # Take oldest chunk (excluding protected tail)
        compress_end = max(0, len(compressed_messages) - PROTECT_LAST)
        compress_start = max(0, compress_end - COMPRESS_CHUNK)
        chunk = compressed_messages[compress_start:compress_end]

        if not chunk:
            break

        logger.info(f"Compressing messages [{compress_start}:{compress_end}] (iteration {iteration})")
        summary_text = await compress_messages(chunk, provider_config)

        # Replace chunk with summary message
        summary_msg = {
            "role": "user",
            "content": f"[CONTEXT SUMMARY - {len(chunk)} messages compressed]\n{summary_text}"
        }
        compressed_messages = (
            compressed_messages[:compress_start] +
            [summary_msg] +
            compressed_messages[compress_end:]
        )

        new_tokens = estimate_tokens(compressed_messages)
        logger.info(f"After compression: ~{new_tokens} tokens ({len(compressed_messages)} messages)")

    return compressed_messages

# ─── Tool implementations ────────────────────────────────────────────────────

async def tool_terminal(command: str, workdir: str = None) -> str:
    """Execute shell command."""
    cwd = workdir or WORKSPACE
    try:
        result = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd
        )
        stdout, stderr = await asyncio.wait_for(result.communicate(), timeout=120)
        output = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        if err and not output:
            return f"stderr: {err[:3000]}"
        if err:
            return f"stdout: {output[:2000]}\nstderr: {err[:1000]}"
        return output[:4000] if output else "(no output)"
    except asyncio.TimeoutError:
        return "Error: command timed out after 120s"
    except Exception as e:
        return f"Error: {e}"

async def tool_bash(script: str, workdir: str = None) -> str:
    """Execute bash script."""
    return await tool_terminal(f"bash -c {json.dumps(script)}", workdir)

async def tool_read_file(path: str, start_line: int = None, end_line: int = None) -> str:
    """Read file contents."""
    full_path = path if path.startswith("/") else os.path.join(WORKSPACE, path)
    try:
        with open(full_path, "r", errors="replace") as f:
            lines = f.readlines()
        if start_line and end_line:
            lines = lines[start_line-1:end_line]
        elif start_line:
            lines = lines[start_line-1:]
        content = "".join(lines)
        if len(content) > 8000:
            content = content[:8000] + f"\n... (truncated, {len(lines)} total lines)"
        return content
    except FileNotFoundError:
        return f"Error: file not found: {full_path}"
    except Exception as e:
        return f"Error reading file: {e}"

async def tool_write_file(path: str, content: str, mode: str = "w") -> str:
    """Write file contents."""
    full_path = path if path.startswith("/") else os.path.join(WORKSPACE, path)
    try:
        Path(full_path).parent.mkdir(parents=True, exist_ok=True)
        with open(full_path, mode, encoding="utf-8") as f:
            f.write(content)
        return f"Written {len(content)} chars to {full_path}"
    except Exception as e:
        return f"Error writing file: {e}"

async def tool_patch_file(path: str, old_str: str, new_str: str) -> str:
    """Replace exact string in file."""
    full_path = path if path.startswith("/") else os.path.join(WORKSPACE, path)
    try:
        with open(full_path, "r", errors="replace") as f:
            content = f.read()
        if old_str not in content:
            return f"Error: string not found in {full_path}"
        count = content.count(old_str)
        if count > 1:
            return f"Error: string found {count} times, must be unique"
        new_content = content.replace(old_str, new_str, 1)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        return f"Patched {full_path}"
    except FileNotFoundError:
        return f"Error: file not found: {full_path}"
    except Exception as e:
        return f"Error patching file: {e}"

async def tool_list_files(path: str = ".", pattern: str = "*") -> str:
    """List files in directory."""
    full_path = path if path.startswith("/") else os.path.join(WORKSPACE, path)
    result = await tool_terminal(
        f"find {full_path} -name '{pattern}' -not -path '*/node_modules/*' "
        f"-not -path '*/.git/*' -not -path '*/__pycache__/*' | head -100"
    )
    return result

async def tool_web_search(query: str) -> str:
    """Search the web using DuckDuckGo."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1"},
                headers={"User-Agent": "Sprinkler MAS/1.0"}
            )
            data = resp.json()
            results = []
            if data.get("AbstractText"):
                results.append(data["AbstractText"])
            for r in data.get("RelatedTopics", [])[:5]:
                if isinstance(r, dict) and r.get("Text"):
                    results.append(r["Text"])
            return "\n".join(results) if results else "No results found"
    except Exception as e:
        return f"Search error: {e}"

async def tool_git(command: str, workdir: str = None) -> str:
    """Execute git command."""
    cwd = workdir or WORKSPACE
    return await tool_terminal(f"git {command}", cwd)


async def tool_spawn_subagent(task: str, role: str = "general", subagent_id: str = None,
                              _parent_session_id: str = None, _system_prompt: str = None,
                              _provider_config: dict = None, _workdir: str = None,
                              _depth: int = 0) -> str:
    """Spawn or reuse an isolated child agent session for a delegated task."""
    from subagents import spawn_subagent
    return await spawn_subagent(
        task=task,
        role=role,
        subagent_id=subagent_id,
        _parent_session_id=_parent_session_id,
        _system_prompt=_system_prompt,
        _provider_config=_provider_config,
        _workdir=_workdir,
        _depth=_depth,
    )

# Tool registry
TOOLS = {
    "terminal": tool_terminal,
    "bash": tool_bash,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
    "list_files": tool_list_files,
    "web_search": tool_web_search,
    "git": tool_git,
    "spawn_subagent": tool_spawn_subagent,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute shell command in workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "workdir": {"type": "string", "description": "Working directory (optional)"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute multi-line bash script",
            "parameters": {
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "Bash script to execute"},
                    "workdir": {"type": "string", "description": "Working directory (optional)"}
                },
                "required": ["script"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {"type": "integer", "description": "Start line (optional)"},
                    "end_line": {"type": "integer", "description": "End line (optional)"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to file (creates directories if needed)",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "File content"},
                    "mode": {"type": "string", "description": "Write mode: w (overwrite) or a (append)", "enum": ["w", "a"]}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Replace exact unique string in file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_str": {"type": "string", "description": "Exact string to replace (must be unique)"},
                    "new_str": {"type": "string", "description": "Replacement string"}
                },
                "required": ["path", "old_str", "new_str"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in directory",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path"},
                    "pattern": {"type": "string", "description": "File pattern (e.g. *.py)"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "git",
            "description": "Execute git command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Git command (without 'git' prefix)"},
                    "workdir": {"type": "string", "description": "Repository path (optional)"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": "Spawn or reuse an isolated subagent session. Returns the subagent final response; no artifacts or summaries are produced.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Task for the subagent"},
                    "role": {"type": "string", "description": "Subagent role (currently informational; default: general)"},
                    "subagent_id": {"type": "string", "description": "Existing subagent id to reuse (optional)"}
                },
                "required": ["task"]
            }
        }
    },
]

# ─── LLM call ────────────────────────────────────────────────────────────────

def _try_repair_json(s: str) -> str:
    """Attempt to repair truncated JSON by closing open brackets/strings."""
    s = s.strip()
    if not s:
        return "{}"
    # Already valid
    try:
        json.loads(s)
        return s
    except Exception:
        pass
    # Count open braces/brackets and close them
    stack = []
    in_string = False
    escape_next = False
    for ch in s:
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"' and not in_string:
            in_string = True
        elif ch == '"' and in_string:
            in_string = False
        elif not in_string:
            if ch in ("{", "["):
                stack.append("}" if ch == "{" else "]")
            elif ch in ("}", "]"):
                if stack and stack[-1] == ch:
                    stack.pop()
    # Close open string if any
    repaired = s
    if in_string:
        repaired += '"'
    # Close brackets in reverse
    repaired += "".join(reversed(stack))
    try:
        json.loads(repaired)
        return repaired
    except Exception:
        return "{}"


def _is_truncated_tool_call(tool_calls: list) -> bool:
    """Check if any tool call has invalid/truncated JSON arguments."""
    for tc in tool_calls:
        args = tc.get("function", {}).get("arguments", "")
        try:
            json.loads(args)
        except Exception:
            return True
    return False


async def _post_once(client: httpx.AsyncClient, url: str,
                     payload: dict, headers: dict) -> dict:
    """Single LLM POST with 502/503 retry. Logs request/response for auditing."""
    turn_id = uuid.uuid4().hex[:8]
    # Audit request (redacted auth)
    req_payload = {**payload, "messages": "[redacted]"}
    write_api_audit("request", {
        "turn_id": turn_id,
        "url": url,
        "headers": _redact_headers(headers),
        "payload": req_payload,
        "msg_count": len(payload.get("messages", [])),
    })

    for retry in range(3):
        resp = await client.post(url, json=payload, headers=headers)
        status = resp.status_code

        try:
            resp_data = resp.json()
        except Exception:
            resp_data = {"raw": resp.text[:2000]}

        write_api_audit("response", {
            "turn_id": turn_id,
            "status": status,
            "retry": retry,
            "response": resp_data,
        })

        if status in (502, 503):
            logger.warning(f"LLM {status}, retry {retry+1}/3")
            await asyncio.sleep(5)
            continue
        resp.raise_for_status()
        return resp_data
    raise Exception("LLM 502/503 after all retries")


async def call_llm(messages: list, provider_config: dict) -> dict:
    """
    Call LLM API with full truncation handling:
    - Text responses: auto-continue on finish_reason=length
    - Tool calls: repair truncated JSON args, re-request if needed
    - 502/503: retry with backoff
    """
    base_url = provider_config["base_url"].rstrip("/")
    api_key = provider_config.get("api_key", "")
    model = provider_config["model"]
    max_tokens = provider_config.get("max_tokens", MAX_TOKENS)
    url = f"{base_url}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "max_tokens": max_tokens,
        "stream": False,
    }
    payload.pop("max_completion_tokens", None)

    async with httpx.AsyncClient(timeout=180) as client:
        for attempt in range(3):
            try:
                data = await _post_once(client, url, payload, headers)
                choice = data["choices"][0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message", {})
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls") or []

                # ── Case 1: text truncated ────────────────────────────────
                if finish_reason == "length" and not tool_calls:
                    logger.info("Text truncated, assembling continuation...")
                    full_content = content
                    cont_messages = list(messages)
                    for i in range(10):
                        cont_messages.append({"role": "assistant", "content": full_content})
                        cont_messages.append({"role": "user",
                            "content": "Continue exactly from where you stopped. Do not repeat anything."})
                        cont_data = await _post_once(
                            client, url, {**payload, "messages": cont_messages}, headers)
                        cont_choice = cont_data["choices"][0]
                        cont_content = cont_choice.get("message", {}).get("content") or ""
                        cont_finish = cont_choice.get("finish_reason")
                        full_content += cont_content
                        logger.info(f"Continuation {i+1}: +{len(cont_content)} chars, finish={cont_finish}")
                        if cont_finish != "length":
                            break
                    data["choices"][0]["message"]["content"] = full_content
                    data["choices"][0]["finish_reason"] = "stop"
                    return data

                # ── Case 2: tool_call JSON truncated ─────────────────────
                if tool_calls and (finish_reason == "length" or _is_truncated_tool_call(tool_calls)):
                    logger.info("Tool call truncated, attempting repair...")

                    # First try: repair JSON in place
                    repaired = []
                    all_valid = True
                    for tc in tool_calls:
                        tc = dict(tc)
                        fn = dict(tc.get("function", {}))
                        args_raw = fn.get("arguments", "")
                        try:
                            json.loads(args_raw)
                            repaired.append(tc)
                        except Exception:
                            fixed = _try_repair_json(args_raw)
                            if fixed != "{}":
                                fn["arguments"] = fixed
                                tc["function"] = fn
                                repaired.append(tc)
                                logger.info(f"Repaired args for {fn.get('name')}: {fixed[:100]}")
                            else:
                                all_valid = False
                                logger.warning(f"Could not repair args for {fn.get('name')}, will re-request")

                    if all_valid:
                        data["choices"][0]["message"]["tool_calls"] = repaired
                        data["choices"][0]["finish_reason"] = "tool_calls"
                        return data

                    # Second try: re-request with explicit instruction to complete
                    logger.info("Re-requesting complete tool call...")
                    partial_assistant = {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": tool_calls
                    }
                    retry_messages = list(messages) + [
                        partial_assistant,
                        {"role": "user",
                         "content": "Your previous tool call was truncated. "
                                    "Please repeat it with complete valid JSON arguments."}
                    ]
                    retry_data = await _post_once(
                        client, url, {**payload, "messages": retry_messages}, headers)
                    retry_choice = retry_data["choices"][0]
                    retry_calls = retry_choice.get("message", {}).get("tool_calls") or []
                    if retry_calls and not _is_truncated_tool_call(retry_calls):
                        logger.info("Re-request succeeded with complete tool calls")
                        return retry_data

                    # Last resort: use repaired version
                    logger.warning("Re-request also failed, using best-effort repair")
                    data["choices"][0]["message"]["tool_calls"] = repaired if repaired else tool_calls
                    data["choices"][0]["finish_reason"] = "tool_calls"
                    return data

                # ── Case 3: normal response ───────────────────────────────
                return data

            except httpx.TimeoutException:
                logger.error(f"LLM timeout attempt {attempt+1}")
                if attempt == 2:
                    raise
                await asyncio.sleep(10)

    raise Exception("LLM call failed after all retries")

# ─── Agent loop ──────────────────────────────────────────────────────────────

async def run_agent(
    session_id: str,
    system_prompt: str,
    provider_config: dict,
    workdir: str = None,
    on_message=None,
    on_tool_call=None,
    subagent_depth: int = 0,
):
    """
    Main agent loop with proper tool-calling.
    Returns final response text.
    """
    # Override global WORKSPACE for this session
    session_workspace = workdir or WORKSPACE
    messages = load_messages(session_id)

    for turn in range(MAX_TURNS):
        # Smart context management with compression
        trimmed = await manage_context(messages, system_prompt, provider_config)
        api_messages = [{"role": "system", "content": system_prompt}] + trimmed

        logger.info(f"Turn {turn+1}: {len(api_messages)} messages, "
                    f"~{estimate_tokens(api_messages)} tokens")

        try:
            data = await call_llm(api_messages, provider_config)
        except Exception as e:
            error_msg = f"❌ LLM error: {e}"
            logger.error(error_msg)
            return error_msg

        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason", "stop")
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        # Save assistant message
        assistant_msg = {"role": "assistant", "content": content if content else None}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)
        save_message(session_id, "assistant", content or "",
                     tool_calls=tool_calls if tool_calls else None)

        # No tool calls — we're done
        if not tool_calls:
            if content and on_message:
                await on_message(content)
            return content

        # Execute tool calls
        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name", "")
            fn_args_raw = tc.get("function", {}).get("arguments", "{}")
            tc_id = tc.get("id", f"call_{int(time.time())}")

            try:
                fn_args = json.loads(fn_args_raw)
            except json.JSONDecodeError:
                fn_args = {}

            logger.info(f"Tool call: {fn_name}({json.dumps(fn_args)[:100]})")

            if on_tool_call:
                await on_tool_call(fn_name, fn_args)

            # Execute tool
            tool_fn = TOOLS.get(fn_name)
            if tool_fn:
                try:
                    # Inject session workdir as default for tools that support it
                    if fn_name in ("terminal", "bash", "git") and "workdir" not in fn_args:
                        fn_args["workdir"] = session_workspace
                    elif fn_name in ("read_file", "write_file", "patch_file", "list_files"):
                        # Resolve relative paths against session workspace
                        if "path" in fn_args and not fn_args["path"].startswith("/"):
                            fn_args["path"] = os.path.join(session_workspace, fn_args["path"])
                    elif fn_name == "spawn_subagent":
                        fn_args["_parent_session_id"] = session_id
                        fn_args["_system_prompt"] = system_prompt
                        fn_args["_provider_config"] = provider_config
                        fn_args["_workdir"] = session_workspace
                        fn_args["_depth"] = subagent_depth
                    result = await tool_fn(**fn_args)
                except Exception as e:
                    result = f"Tool error: {e}"
            else:
                result = f"Unknown tool: {fn_name}"

            logger.info(f"Tool result: {str(result)[:200]}")

            # Add tool result to messages
            tool_result_msg = {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": str(result)
            }
            messages.append(tool_result_msg)
            save_message(session_id, "tool", str(result),
                         tool_call_id=tc_id, tool_name=fn_name)

        # Continue loop with tool results

    return "Max turns reached"
