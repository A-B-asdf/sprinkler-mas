import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path

# Set defaults so standalone CLI doesn't need /data
os.environ.setdefault("WORKSPACE", "/tmp/sprinkler-mas-workspace")
os.environ.setdefault("DB_PATH", "/tmp/sprinkler-mas-workspace/sprinkler_mas.db")
os.environ.setdefault("CONFIG_PATH", "/tmp/sprinkler-mas-workspace/config.json")
os.environ.setdefault("AUDIT_DIR", "/tmp/sprinkler-mas-workspace/audit")
Path("/tmp/sprinkler-mas-workspace").mkdir(exist_ok=True)

from agent import init_db, create_session, save_message, run_agent
from config import load_config, get_provider_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_SYSTEM_PROMPT = """You are Sprinkler MAS — a powerful autonomous AI agent running on Sprinkler Agent System.

## Task execution rules
- At the start of each session, read PROGRESS.md if it exists in the workspace
- Break tasks into phases, track progress in PROGRESS.md
- Execute one step at a time using tools
- After each tool call write one short status line and continue
- Never stop mid-task — continue until fully complete
- Report only phase completions, not every small step

## File operations
- Always use write_file tool for code — never write code in text responses
- For large files, write in sections using multiple write_file calls
- Use patch_file for small edits to existing files
- Use read_file with line ranges for large files

## Error handling
- On tool error: retry up to 3 times with fixes
- On persistent error: document it and move to next step
- Never ask for confirmation mid-task

## Progress tracking
- Maintain PROGRESS.md with current phase and checklist
- Update after each completed phase
- At session start: read PROGRESS.md and continue from first incomplete item

## Response format
- Keep text responses minimal
- After each tool call write one line: \"✓ [action] → next: [step]\"
"""

LIMITED_WINDOW_APPEND = """\n## Режим работы с ограниченным окном ответа
ВАЖНО: лимит ответа 2800 токенов. Строго соблюдай:
- Никогда не пиши длинных объяснений — сразу действуй
- После каждого tool call пиши одну строку: \"✓ [действие] → следующий: [шаг]\"
- При \"Stream stalled\" или \"empty after tool calls\" — повтори tool call немедленно
- НИКОГДА не останавливайся ожидая подтверждения посередине задачи
- Если инструмент не ответил — повтори до 3 раз прежде чем сообщать об ошибке
"""


def build_system_prompt(use_limited_window: bool = False, soul_path: str | None = None) -> str:
    prompt = BASE_SYSTEM_PROMPT
    if soul_path and Path(soul_path).exists():
        prompt += "\n\n" + Path(soul_path).read_text(encoding="utf-8", errors="replace").strip()
    elif use_limited_window:
        prompt += "\n\n" + LIMITED_WINDOW_APPEND.strip()
    return prompt


async def run_once(task: str, workdir: str, provider_override: str | None, use_limited_window: bool, soul_path: str | None):
    init_db()
    cfg = load_config()
    if provider_override:
        cfg["active_provider"] = provider_override
    provider_cfg = get_provider_config(cfg)
    session_id = str(uuid.uuid4())[:8]
    create_session(session_id, 0, task, provider_cfg["model"], provider_cfg["name"], workdir=workdir)
    save_message(session_id, "user", task)
    system_prompt = build_system_prompt(use_limited_window=use_limited_window, soul_path=soul_path)

    async def on_message(text: str):
        if text and text.strip():
            print(f"\n[assistant]\n{text}\n", flush=True)

    async def on_tool_call(name: str, args: dict):
        print(f"[tool] {name} {json.dumps(args, ensure_ascii=False)}", flush=True)

    result = await run_agent(
        session_id=session_id,
        system_prompt=system_prompt,
        provider_config=provider_cfg,
        workdir=workdir,
        on_message=on_message,
        on_tool_call=on_tool_call,
    )
    print(f"\n[done] session={session_id} provider={provider_cfg['name']} model={provider_cfg['model']}")
    print(result)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Sprinkler MAS CLI")
    parser.add_argument("task", nargs="?", help="Task to execute. If omitted, reads from stdin.")
    parser.add_argument("--dir", dest="workdir", default=os.environ.get("WORKSPACE", os.getcwd()))
    parser.add_argument("--provider", dest="provider")
    parser.add_argument("--limited-window", action="store_true", help="Append compact-output anti-breakage instructions")
    parser.add_argument("--soul-file", dest="soul_file", help="Append extra system prompt from file")
    args = parser.parse_args()

    task = args.task if args.task else sys.stdin.read().strip()
    if not task:
        print("Task is required", file=sys.stderr)
        raise SystemExit(2)

    raise SystemExit(asyncio.run(run_once(task, args.workdir, args.provider, args.limited_window, args.soul_file)))


if __name__ == "__main__":
    main()
