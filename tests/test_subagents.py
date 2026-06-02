import json
import sqlite3

import pytest


@pytest.mark.asyncio
async def test_spawn_subagent_create_and_reuse(monkeypatch, tmp_path):
    import agent

    db_path = tmp_path / "sprinkler_mas.db"
    monkeypatch.setattr(agent, "DB_PATH", str(db_path))
    monkeypatch.setattr(agent, "WORKSPACE", str(tmp_path))
    agent.init_db()

    parent_session_id = "parent-session"
    provider_config = {"model": "fake-model", "name": "fake-provider"}
    agent.create_session(parent_session_id, 1, "parent task", "fake-model", "fake-provider", workdir=str(tmp_path))
    agent.save_message(parent_session_id, "user", "parent asks for delegation")

    calls = []

    async def fake_run_agent(session_id, system_prompt, provider_config, workdir=None,
                             on_message=None, on_tool_call=None, subagent_depth=0):
        conn = sqlite3.connect(db_path)
        status = conn.execute(
            "SELECT status FROM subagents WHERE session_id=?",
            (session_id,),
        ).fetchone()
        conn.close()
        assert status == ("busy",)
        calls.append({
            "session_id": session_id,
            "system_prompt": system_prompt,
            "provider_config": provider_config,
            "workdir": workdir,
            "subagent_depth": subagent_depth,
        })
        agent.save_message(session_id, "assistant", f"final response #{len(calls)}")
        return f"final response #{len(calls)}"

    monkeypatch.setattr(agent, "run_agent", fake_run_agent)

    assert "spawn_subagent" in agent.TOOLS
    assert any(s["function"]["name"] == "spawn_subagent" for s in agent.TOOL_SCHEMAS)

    raw_result = await agent.TOOLS["spawn_subagent"](
        task="do child work",
        role="general",
        _parent_session_id=parent_session_id,
        _system_prompt="system prompt",
        _provider_config=provider_config,
        _workdir=str(tmp_path),
    )
    result = json.loads(raw_result)

    assert set(result) == {"subagent_id", "session_id", "role", "status", "response"}
    assert result["role"] == "general"
    assert result["status"] == "done"
    assert result["response"] == "final response #1"
    assert "summary" not in result
    assert "artifacts" not in result
    assert result["session_id"] != parent_session_id
    assert calls[0]["session_id"] == result["session_id"]
    assert calls[0]["subagent_depth"] == 1

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT subagent_id, parent_session_id, session_id, role, task, status, last_error "
        "FROM subagents WHERE subagent_id=?",
        (result["subagent_id"],),
    ).fetchone()
    assert row == (
        result["subagent_id"],
        parent_session_id,
        result["session_id"],
        "general",
        "do child work",
        "done",
        None,
    )

    child_messages = conn.execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
        (result["session_id"],),
    ).fetchall()
    assert child_messages[0] == ("user", "do child work")
    assert child_messages[-1] == ("assistant", "final response #1")

    parent_messages = conn.execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
        (parent_session_id,),
    ).fetchall()
    conn.close()
    assert parent_messages == [("user", "parent asks for delegation")]

    reused_raw = await agent.TOOLS["spawn_subagent"](
        task="continue child work",
        role="general",
        subagent_id=result["subagent_id"],
        _parent_session_id=parent_session_id,
        _system_prompt="system prompt",
        _provider_config=provider_config,
        _workdir=str(tmp_path),
    )
    reused = json.loads(reused_raw)

    assert reused["subagent_id"] == result["subagent_id"]
    assert reused["session_id"] == result["session_id"]
    assert reused["response"] == "final response #2"
    assert calls[1]["session_id"] == result["session_id"]

    conn = sqlite3.connect(db_path)
    user_messages = conn.execute(
        "SELECT content FROM messages WHERE session_id=? AND role='user' ORDER BY id",
        (result["session_id"],),
    ).fetchall()
    parent_after = conn.execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
        (parent_session_id,),
    ).fetchall()
    conn.close()
    assert user_messages == [("do child work",), ("continue child work",)]
    assert parent_after == [("user", "parent asks for delegation")]


@pytest.mark.asyncio
async def test_spawn_subagent_depth_guard(monkeypatch, tmp_path):
    import agent

    monkeypatch.setattr(agent, "DB_PATH", str(tmp_path / "depth.db"))
    agent.init_db()
    agent.create_session("parent", 1, "parent", "m", "p", workdir=str(tmp_path))

    result = await agent.TOOLS["spawn_subagent"](
        task="too deep",
        _parent_session_id="parent",
        _system_prompt="system",
        _provider_config={"model": "m", "name": "p"},
        _workdir=str(tmp_path),
        _depth=3,
    )

    assert "max depth" in result.lower()
