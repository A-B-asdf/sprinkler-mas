"""
Sprinkler MAS Telegram bot interface
"""
import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    filters, ContextTypes, ConversationHandler
)

from agent import (
    init_db, create_session, get_active_session,
    close_session, load_messages, save_message, run_agent
)
from config import load_config, save_config, get_provider_config, list_providers, add_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

ALLOWED_USER_ID = int(os.environ.get("TELEGRAM_USER_ID", "0"))
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")

# Conversation states for /add_provider wizard
(PROV_NAME, PROV_URL, PROV_KEY, PROV_MODEL, PROV_TOKENS) = range(5)

# Track active agent tasks
active_tasks: dict[int, asyncio.Task] = {}
last_response_time: dict[int, float] = {}
# Temp storage for conversation wizards
wizard_data: dict[int, dict] = {}

SYSTEM_PROMPT = """You are Sprinkler MAS — a powerful autonomous AI agent running on Sprinkler Agent System.

## Task execution rules
- At the start of each session, read PROGRESS.md if it exists in the workspace
- Break tasks into phases, track progress in PROGRESS.md
- Execute one step at a time using tools
- After each tool call, proceed to the next step without waiting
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
- Maintain /workspace/PROGRESS.md with current phase and checklist
- Update after each completed phase
- At session start: read PROGRESS.md and continue from first incomplete item

## Response format
- Status updates: "✓ [action] → next: [step]"
- Phase complete: "✅ Phase N done: [summary]"
- Keep text responses minimal — let tools do the work
"""


def auth_check(user_id: int) -> bool:
    return ALLOWED_USER_ID == 0 or user_id == ALLOWED_USER_ID


def _split_message(text: str, max_len: int = 4000) -> list:
    if len(text) <= max_len:
        return [text]
    chunks = []
    while text:
        chunks.append(text[:max_len])
        text = text[max_len:]
    return chunks


# ─── Basic commands ───────────────────────────────────────────────────────────

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not auth_check(update.effective_user.id):
        return
    await update.message.reply_text(
        "🤖 *Sprinkler MAS* ready!\n\n"
        "*Task commands:*\n"
        "/new `<task> [--dir /path]` — start task\n"
        "/stop — stop current task\n"
        "/status — show progress\n"
        "/history — last responses\n\n"
        "*Directory:*\n"
        "/workdir `[/path]` — get/set default workdir\n\n"
        "*Model commands:*\n"
        "/model — switch provider (buttons)\n"
        "/providers — list providers\n"
        "/add\\_provider — add new provider\n"
        "/set\\_model `<provider> <model>` — change model\n"
        "/set\\_timeout `<seconds>` — auto-continue timeout\n\n"
        "*Config:*\n"
        "/config — show full config\n"
        "/set\\_key `<provider> <api_key>` — update API key",
        parse_mode="Markdown"
    )

async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await cmd_start(update, ctx)


# ─── Task commands ────────────────────────────────────────────────────────────

async def cmd_new(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return

    raw = " ".join(ctx.args) if ctx.args else ""
    if not raw:
        await update.message.reply_text(
            "Usage: /new <task> [--dir /path]\n"
            "Example: /new Continue OmniForge v3 --dir /workspace/omniforge-v3"
        )
        return

    # Parse --dir flag
    workdir = None
    task = raw
    if "--dir" in raw:
        parts = raw.split("--dir", 1)
        task = parts[0].strip()
        workdir = parts[1].strip().split()[0]

    # Fallback to saved workdir from config
    if not workdir:
        cfg = load_config()
        workdir = cfg.get("default_workdir", None)

    if user_id in active_tasks and not active_tasks[user_id].done():
        active_tasks[user_id].cancel()
        await update.message.reply_text("⏹ Stopped previous task")

    existing = get_active_session(user_id)
    if existing:
        close_session(existing["session_id"])

    cfg = load_config()
    provider_cfg = get_provider_config(cfg)
    session_id = str(uuid.uuid4())[:8]
    create_session(session_id, user_id, task, provider_cfg["model"],
                   provider_cfg["name"], workdir=workdir)
    save_message(session_id, "user", task)

    dir_info = f"\nDir: `{workdir}`" if workdir else ""
    await update.message.reply_text(
        f"🚀 Starting...\nModel: `{provider_cfg['model']}`\nSession: `{session_id}`{dir_info}",
        parse_mode="Markdown"
    )

    task_coro = _run_agent_task(update, ctx, session_id, provider_cfg, workdir)
    active_tasks[user_id] = asyncio.create_task(task_coro)


async def _run_agent_task(update: Update, ctx: ContextTypes.DEFAULT_TYPE,
                          session_id: str, provider_cfg: dict, workdir: str = None):
    user_id = update.effective_user.id
    bot = ctx.bot
    chat_id = update.effective_chat.id

    async def on_message(text: str):
        if text and text.strip():
            for chunk in _split_message(text):
                try:
                    await bot.send_message(chat_id=chat_id, text=chunk)
                except Exception:
                    pass
        last_response_time[user_id] = time.time()

    async def on_tool_call(name: str, args: dict):
        args_preview = json.dumps(args)[:80]
        try:
            await bot.send_message(
                chat_id=chat_id,
                text=f"🔧 `{name}`: `{args_preview}`",
                parse_mode="Markdown"
            )
        except Exception:
            pass
        last_response_time[user_id] = time.time()

    try:
        last_response_time[user_id] = time.time()
        result = await run_agent(
            session_id=session_id,
            system_prompt=SYSTEM_PROMPT,
            provider_config=provider_cfg,
            workdir=workdir,
            on_message=on_message,
            on_tool_call=on_tool_call,
        )
        close_session(session_id)
        await bot.send_message(chat_id=chat_id,
            text=f"✅ Task complete\nSession `{session_id}` closed",
            parse_mode="Markdown")
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.exception("Agent error")
        await bot.send_message(chat_id=chat_id, text=f"❌ Agent error: {e}")


async def cmd_stop(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    if user_id in active_tasks and not active_tasks[user_id].done():
        active_tasks[user_id].cancel()
        session = get_active_session(user_id)
        if session:
            close_session(session["session_id"])
        await update.message.reply_text("⏹ Task stopped")
    else:
        await update.message.reply_text("No active task")


async def cmd_workdir(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Set default working directory: /workdir [/path]"""
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    cfg = load_config()
    if ctx.args:
        path = ctx.args[0]
        cfg["default_workdir"] = path
        save_config(cfg)
        await update.message.reply_text(f"✅ Default workdir set to `{path}`", parse_mode="Markdown")
    else:
        current = cfg.get("default_workdir", "/workspace")
        await update.message.reply_text(
            f"Current workdir: `{current}`\n\n"
            f"Usage: `/workdir /path/to/project`\n"
            f"Or per-task: `/new <task> --dir /path`",
            parse_mode="Markdown"
        )


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    session = get_active_session(user_id)
    if not session:
        await update.message.reply_text("No active session")
        return
    msgs = load_messages(session["session_id"])
    tool_count = sum(1 for m in msgs if m.get("role") == "tool")
    is_running = user_id in active_tasks and not active_tasks[user_id].done()
    idle = int(time.time() - last_response_time.get(user_id, time.time()))
    await update.message.reply_text(
        f"📊 *Status*\n"
        f"Session: `{session['session_id']}`\n"
        f"Task: {session['task'][:100]}\n"
        f"Model: `{session['model']}`\n"
        f"Dir: `{session.get('workdir', '/workspace')}`\n"
        f"Messages: {len(msgs)} | Tools: {tool_count}\n"
        f"Running: {'✅' if is_running else '⏹'} | Idle: {idle}s",
        parse_mode="Markdown"
    )


async def cmd_history(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    session = get_active_session(user_id)
    if not session:
        await update.message.reply_text("No active session")
        return
    msgs = load_messages(session["session_id"])
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant" and m.get("content")][-5:]
    if not assistant_msgs:
        await update.message.reply_text("No responses yet")
        return
    text = "📜 *Last responses:*\n\n"
    for m in assistant_msgs:
        text += f"• {str(m.get('content', ''))[:200]}\n\n"
    await update.message.reply_text(text, parse_mode="Markdown")


# ─── Model / Provider commands ────────────────────────────────────────────────

async def cmd_providers(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    cfg = load_config()
    providers = list_providers(cfg)
    current = get_provider_config(cfg)
    lines = [f"*Active:* `{current['name']}` — `{current['model']}`\n"]
    for p in providers:
        marker = "▶" if p["name"] == current["name"] else "  "
        lines.append(f"{marker} {p['index']}. `{p['name']}`\n   `{p['model']}`")
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def cmd_model(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    cfg = load_config()
    providers = list_providers(cfg)

    if ctx.args:
        target = " ".join(ctx.args)
        for p in providers:
            if p["name"].lower() == target.lower() or str(p["index"]) == target:
                cfg["active_provider"] = p["name"]
                save_config(cfg)
                await update.message.reply_text(
                    f"✅ Switched to `{p['name']}`\nModel: `{p['model']}`",
                    parse_mode="Markdown"
                )
                return
        await update.message.reply_text(f"Provider '{target}' not found")
        return

    # Show inline keyboard to switch
    keyboard = []
    current = cfg.get("active_provider", "")
    for p in providers:
        label = f"{'✅ ' if p['name'] == current else ''}{p['name']} — {p['model'][:30]}"
        keyboard.append([InlineKeyboardButton(label, callback_data=f"switch_provider:{p['name']}")])
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("Select provider:", reply_markup=reply_markup)


async def callback_switch_provider(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not auth_check(query.from_user.id):
        return
    await query.answer()
    provider_name = query.data.split(":", 1)[1]
    cfg = load_config()
    cfg["active_provider"] = provider_name
    save_config(cfg)
    provider_cfg = get_provider_config(cfg)
    await query.edit_message_text(
        f"✅ Switched to `{provider_name}`\nModel: `{provider_cfg['model']}`",
        parse_mode="Markdown"
    )


async def cmd_set_model(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Change model for a provider: /set_model <provider_name> <model_name>"""
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    if not ctx.args or len(ctx.args) < 2:
        await update.message.reply_text("Usage: /set\\_model `<provider_name> <model_name>`", parse_mode="Markdown")
        return
    provider_name = ctx.args[0]
    model_name = ctx.args[1]
    cfg = load_config()
    found = False
    for p in cfg.get("providers", []):
        if p["name"] == provider_name:
            p["model"] = model_name
            found = True
            break
    if not found:
        await update.message.reply_text(f"Provider '{provider_name}' not found")
        return
    save_config(cfg)
    await update.message.reply_text(
        f"✅ `{provider_name}` model set to `{model_name}`",
        parse_mode="Markdown"
    )


async def cmd_set_key(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Update API key: /set_key <provider_name> <api_key>"""
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    if not ctx.args or len(ctx.args) < 2:
        await update.message.reply_text("Usage: /set\\_key `<provider_name> <api_key>`", parse_mode="Markdown")
        return
    provider_name = ctx.args[0]
    api_key = ctx.args[1]
    cfg = load_config()
    found = False
    for p in cfg.get("providers", []):
        if p["name"] == provider_name:
            p["api_key"] = api_key
            found = True
            break
    if not found:
        await update.message.reply_text(f"Provider '{provider_name}' not found")
        return
    save_config(cfg)
    # Delete the message with the key for security
    try:
        await update.message.delete()
    except Exception:
        pass
    await update.effective_chat.send_message(
        f"✅ API key updated for `{provider_name}`",
        parse_mode="Markdown"
    )


async def cmd_set_timeout(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Set auto-continue timeout: /set_timeout <seconds>"""
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    if not ctx.args:
        current = os.environ.get("AUTO_CONTINUE_TIMEOUT", "60")
        await update.message.reply_text(f"Current timeout: {current}s\nUsage: /set\\_timeout `<seconds>`", parse_mode="Markdown")
        return
    try:
        seconds = int(ctx.args[0])
    except ValueError:
        await update.message.reply_text("Must be a number")
        return
    cfg = load_config()
    cfg["auto_continue_timeout"] = seconds
    save_config(cfg)
    await update.message.reply_text(f"✅ Auto-continue timeout set to {seconds}s")


async def cmd_config(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Show current config (masked keys)."""
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    cfg = load_config()
    lines = [f"*Active provider:* `{cfg.get('active_provider', 'none')}`\n"]
    lines.append(f"*Auto-continue:* `{cfg.get('auto_continue_timeout', 60)}s`\n")
    lines.append("*Providers:*")
    for p in cfg.get("providers", []):
        key = p.get("api_key", "")
        masked = key[:8] + "..." if len(key) > 8 else ("(not set)" if not key else key)
        lines.append(
            f"\n`{p['name']}`\n"
            f"  URL: `{p['base_url']}`\n"
            f"  Model: `{p['model']}`\n"
            f"  Key: `{masked}`\n"
            f"  MaxTokens: `{p.get('max_tokens', 8000)}`"
        )
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


# ─── Add provider wizard ──────────────────────────────────────────────────────

async def cmd_add_provider(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return
    wizard_data[user_id] = {}
    await update.message.reply_text(
        "➕ *Add provider wizard*\n\nStep 1/5: Enter provider name (e.g. `my-openai`)",
        parse_mode="Markdown"
    )
    return PROV_NAME


async def wizard_name(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    wizard_data[user_id]["name"] = update.message.text.strip()
    await update.message.reply_text("Step 2/5: Enter base URL (e.g. `https://api.openai.com/v1`)", parse_mode="Markdown")
    return PROV_URL


async def wizard_url(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    wizard_data[user_id]["base_url"] = update.message.text.strip()
    await update.message.reply_text("Step 3/5: Enter API key (will be deleted from chat)")
    return PROV_KEY


async def wizard_key(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    wizard_data[user_id]["api_key"] = update.message.text.strip()
    try:
        await update.message.delete()
    except Exception:
        pass
    await update.effective_chat.send_message("Step 4/5: Enter model name (e.g. `gpt-4o`)")
    return PROV_MODEL


async def wizard_model(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    wizard_data[user_id]["model"] = update.message.text.strip()
    await update.message.reply_text("Step 5/5: Max output tokens (e.g. `8000`, or send `skip` for default)")
    return PROV_TOKENS


async def wizard_tokens(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()
    try:
        max_tokens = int(text) if text.lower() != "skip" else 8000
    except ValueError:
        max_tokens = 8000

    data = wizard_data.pop(user_id, {})
    cfg = load_config()
    add_provider(cfg, data["name"], data["base_url"], data["api_key"],
                 data["model"], max_tokens)
    save_config(cfg)

    await update.message.reply_text(
        f"✅ Provider `{data['name']}` added!\n"
        f"Model: `{data['model']}`\n"
        f"Use /model to switch to it.",
        parse_mode="Markdown"
    )
    return ConversationHandler.END


async def wizard_cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    wizard_data.pop(update.effective_user.id, None)
    await update.message.reply_text("Cancelled")
    return ConversationHandler.END


# ─── Plain message handler ────────────────────────────────────────────────────

async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not auth_check(user_id):
        return

    text = update.message.text.strip()
    session = get_active_session(user_id)

    if not session:
        ctx.args = text.split()
        await cmd_new(update, ctx)
        return

    is_running = user_id in active_tasks and not active_tasks[user_id].done()
    if is_running:
        await update.message.reply_text("⏳ Agent is working... /stop to interrupt")
        return

    save_message(session["session_id"], "user", text)
    cfg = load_config()
    provider_cfg = get_provider_config(cfg)
    active_tasks[user_id] = asyncio.create_task(
        _run_agent_task(update, ctx, session["session_id"], provider_cfg)
    )


# ─── Auto-continue watchdog ──────────────────────────────────────────────────

async def watchdog_job(ctx: ContextTypes.DEFAULT_TYPE):
    cfg = load_config()
    auto_timeout = cfg.get("auto_continue_timeout",
                           int(os.environ.get("AUTO_CONTINUE_TIMEOUT", "60")))
    now = time.time()

    for user_id, last_time in list(last_response_time.items()):
        if now - last_time < auto_timeout:
            continue
        session = get_active_session(user_id)
        if not session:
            continue
        is_running = user_id in active_tasks and not active_tasks[user_id].done()
        if is_running:
            continue

        logger.info(f"Auto-continue for user {user_id}")
        last_response_time[user_id] = now

        try:
            provider_cfg = get_provider_config(cfg)
            save_message(session["session_id"], "user",
                "Continue from where you stopped. Check PROGRESS.md and proceed with next incomplete item.")

            chat_id = user_id

            async def send_msg(text):
                for chunk in _split_message(text):
                    await ctx.bot.send_message(chat_id=chat_id, text=chunk)

            async def send_tool(name, args):
                await ctx.bot.send_message(chat_id=chat_id,
                    text=f"🔧 `{name}`: `{json.dumps(args)[:80]}`",
                    parse_mode="Markdown")

            result = await run_agent(
                session_id=session["session_id"],
                system_prompt=SYSTEM_PROMPT,
                provider_config=provider_cfg,
                workdir=session.get("workdir"),
                on_message=send_msg,
                on_tool_call=send_tool,
            )
            if result:
                await ctx.bot.send_message(chat_id=chat_id, text="✅ Auto-continue complete")
                close_session(session["session_id"])

        except Exception as e:
            logger.error(f"Auto-continue error: {e}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    init_db()

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    # Add provider wizard
    add_provider_conv = ConversationHandler(
        entry_points=[CommandHandler("add_provider", cmd_add_provider)],
        states={
            PROV_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, wizard_name)],
            PROV_URL: [MessageHandler(filters.TEXT & ~filters.COMMAND, wizard_url)],
            PROV_KEY: [MessageHandler(filters.TEXT & ~filters.COMMAND, wizard_key)],
            PROV_MODEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, wizard_model)],
            PROV_TOKENS: [MessageHandler(filters.TEXT & ~filters.COMMAND, wizard_tokens)],
        },
        fallbacks=[CommandHandler("cancel", wizard_cancel)],
    )

    app.add_handler(add_provider_conv)
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("new", cmd_new))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("history", cmd_history))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("providers", cmd_providers))
    app.add_handler(CommandHandler("set_model", cmd_set_model))
    app.add_handler(CommandHandler("set_key", cmd_set_key))
    app.add_handler(CommandHandler("workdir", cmd_workdir))
    app.add_handler(CommandHandler("config", cmd_config))
    app.add_handler(CallbackQueryHandler(callback_switch_provider, pattern="^switch_provider:"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Watchdog every 30s
    app.job_queue.run_repeating(watchdog_job, interval=30, first=30)

    logger.info("Sprinkler MAS started")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
