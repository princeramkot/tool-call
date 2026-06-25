"""
PydanticAI Agent — Learn: Tool Calling · Agent Loop · Memory
============================================================
A personal dev assistant that knows about you (SDE2, 5 YOE, exploring AI/LLM).
Run:  python agent.py
"""

import os
import json
import datetime
from typing import Any
from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.groq import GroqModel
from pydantic import BaseModel

load_dotenv()

# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT 1 — MEMORY
# ══════════════════════════════════════════════════════════════════════════════
# An agent has no memory between calls by default — it's stateless like an API.
# We solve this in two ways:
#
#   a) Short-term  → message_history: the raw conversation turns passed back in
#                    each call. This is just a list the app manages itself.
#
#   b) Long-term   → "deps" (dependencies): structured data you inject at
#                    runtime — user profile, DB connections, session state.
#                    PydanticAI calls this the *dependency* pattern.
#
# Below, `UserProfile` is the long-term memory and `conversation_history`
# is the short-term memory.

class UserProfile(BaseModel):
    """Injected into every agent run — this is the agent's long-term memory."""
    name: str        = "Dev"
    role: str        = "SDE 2"
    yoe: int         = 5
    focus: str       = "Exploring AI and LLMs"
    skills: list[str] = ["Python", "FastAPI", "system design", "REST APIs"]
    learning: list[str] = ["RAG", "PydanticAI", "embeddings", "LLM agents"]


# ══════════════════════════════════════════════════════════════════════════════
# AGENT SETUP
# ══════════════════════════════════════════════════════════════════════════════
model = GroqModel("llama-3.3-70b-versatile")

agent = Agent(
    model=model,
    deps_type=UserProfile,          # ← tells PydanticAI what type deps will be
    system_prompt=(
        "You are a sharp, concise dev assistant. "
        "Use the user's profile and available tools to give personalised answers. "
        "Always prefer tool results over guessing. Be direct, no filler."
    ),
)


# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT 2 — TOOL CALLING
# ══════════════════════════════════════════════════════════════════════════════
# A tool is just a Python function decorated with @agent.tool.
# The LLM decides WHEN to call it and with WHAT arguments.
# You never call tools yourself — the agent loop handles that.
#
# RunContext[UserProfile] gives the tool access to:
#   ctx.deps  → the injected UserProfile
#   ctx.messages → full conversation so far

@agent.tool
def get_user_profile(ctx: RunContext[UserProfile]) -> dict:
    """
    Returns the current user's profile: role, experience, skills, and
    what they're currently learning. Call this when the user asks about
    themselves, their background, or for personalised advice.
    """
    p = ctx.deps
    return {
        "name":     p.name,
        "role":     p.role,
        "yoe":      p.yoe,
        "focus":    p.focus,
        "skills":   p.skills,
        "learning": p.learning,
    }


@agent.tool
def get_current_datetime(ctx: RunContext[UserProfile]) -> dict:
    """Returns the current date and time. Use when the user asks what time/day it is."""
    now = datetime.datetime.now()
    return {
        "date": now.strftime("%A, %B %d %Y"),
        "time": now.strftime("%H:%M:%S"),
        "iso":  now.isoformat(),
    }


@agent.tool
def evaluate_skill_gap(
    ctx: RunContext[UserProfile],
    target_role: str,
) -> dict:
    """
    Given a target role (e.g. 'ML Engineer', 'Staff Engineer'), compares
    the user's current skills against what's typically needed and returns
    a gap analysis with actionable next steps.
    """
    p = ctx.deps
    known = set(s.lower() for s in p.skills + p.learning)

    role_requirements: dict[str, list[str]] = {
        "ml engineer":      ["PyTorch", "model training", "MLOps", "feature engineering", "statistics"],
        "staff engineer":   ["system design", "technical leadership", "cross-team impact", "mentoring"],
        "ai engineer":      ["LLMs", "RAG", "embeddings", "vector DBs", "prompt engineering", "agents"],
        "backend engineer": ["databases", "REST APIs", "message queues", "Docker", "system design"],
    }

    key = target_role.lower()
    required = role_requirements.get(key, ["domain expertise", "system thinking", "communication"])

    gaps    = [r for r in required if r.lower() not in known]
    already = [r for r in required if r.lower() in known]

    return {
        "target_role":  target_role,
        "current_role": f"{p.role} with {p.yoe} YOE",
        "already_have": already,
        "gaps":         gaps,
        "next_steps":   [f"Learn {g}" for g in gaps[:3]],
        "readiness":    f"{len(already)}/{len(required)} requirements met",
    }


@agent.tool
def save_note(
    ctx: RunContext[UserProfile],
    title: str,
    content: str,
) -> dict:
    """
    Saves a note to a local JSON file (notes.json). Use when the user wants
    to remember something, save a plan, or bookmark an insight.
    """
    notes_file = "notes.json"
    try:
        with open(notes_file) as f:
            notes: list[dict] = json.load(f)
    except FileNotFoundError:
        notes = []

    entry = {
        "id":        len(notes) + 1,
        "title":     title,
        "content":   content,
        "saved_at":  datetime.datetime.now().isoformat(),
        "saved_by":  ctx.deps.name,
    }
    notes.append(entry)

    with open(notes_file, "w") as f:
        json.dump(notes, f, indent=2)

    return {"status": "saved", "note_id": entry["id"], "title": title}


@agent.tool
def list_notes(ctx: RunContext[UserProfile]) -> dict:
    """Lists all saved notes. Call when the user wants to see their notes."""
    try:
        with open("notes.json") as f:
            notes: list[dict] = json.load(f)
        return {"count": len(notes), "notes": notes}
    except FileNotFoundError:
        return {"count": 0, "notes": [], "message": "No notes saved yet."}


# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT 3 — AGENT LOOP
# ══════════════════════════════════════════════════════════════════════════════
# The agent loop is what makes an agent different from a single LLM call.
# It runs automatically inside agent.run():
#
#   ┌─────────────────────────────────────────┐
#   │  1. LLM receives: system + history +    │
#   │     user message + tool definitions     │
#   │                                         │
#   │  2. LLM responds with EITHER:           │
#   │     a) final text  → loop ends          │
#   │     b) tool_call   → loop continues     │
#   │                                         │
#   │  3. If tool_call:                       │
#   │     - framework calls the Python fn     │
#   │     - result appended to messages       │
#   │     - back to step 1                    │
#   └─────────────────────────────────────────┘
#
# You don't write this loop. PydanticAI runs it for you.
# The key insight: the LLM can call multiple tools across multiple turns
# before producing a final answer.

def run_agent():
    profile = UserProfile()
    history: list[Any] = []          # ← short-term memory: grows each turn

    print("\n╔══════════════════════════════════════════╗")
    print("║  PydanticAI Agent  ·  Tool · Loop · Memory  ║")
    print("╚══════════════════════════════════════════╝")
    print("Commands: 'quit' to exit, 'history' to see messages\n")
    print("Try asking:")
    print("  • What's my skill gap for AI Engineer?")
    print("  • Save a note: start learning LangGraph next week")
    print("  • What time is it?")
    print("  • Tell me about my background\n")

    while True:
        try:
            user_input = input("You › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Bye!")
            break

        if user_input.lower() == "history":
            print(f"\n[{len(history)} messages in history]")
            for m in history[-6:]:
                print(f"  {m.role}: {str(m.content)[:80]}…")
            print()
            continue

        # ── THE AGENT CALL ────────────────────────────────────────────────
        # deps    = long-term memory (UserProfile)
        # message_history = short-term memory (previous turns)
        result = agent.run_sync(
            user_input,
            deps=profile,
            message_history=history,
        )

        # Extend history with the new turns (user + assistant + any tool calls)
        history.extend(result.new_messages())

        print(f"\nAgent › {result.output}\n")
        print(f"  [turns: {len(result.all_messages())} · "
              f"history: {len(history)} messages]\n")


if __name__ == "__main__":
    run_agent()
