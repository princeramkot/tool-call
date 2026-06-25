"""
CONCEPTS.py — Read this before agent.py
========================================
Inline explainers for: Tool Calling · Agent Loop · Memory
No runnable code here — pure learning material.
"""


# ══════════════════════════════════════════════════════════════════════════════
# 1. TOOL CALLING
# ══════════════════════════════════════════════════════════════════════════════
"""
WHAT IT IS:
  A tool is a Python function the LLM can choose to call.
  You define the function. The LLM decides when and how to use it.

HOW IT WORKS UNDER THE HOOD:
  When you register a tool, PydanticAI serialises its signature into
  a JSON Schema and sends it to the model alongside every prompt.

  The model sees something like:
  ┌─────────────────────────────────────────────────┐
  │ Available tools:                                │
  │   evaluate_skill_gap(target_role: str) -> dict  │
  │   save_note(title: str, content: str) -> dict   │
  │   get_current_datetime() -> dict                │
  └─────────────────────────────────────────────────┘

  If the LLM decides to call a tool, it returns structured JSON
  instead of plain text:
  { "tool": "evaluate_skill_gap", "args": { "target_role": "ML Engineer" } }

  PydanticAI intercepts that, calls the actual Python function,
  and feeds the result back to the LLM as a new message.

WHY THIS MATTERS:
  Without tools, an LLM can only work with what's in its training data.
  Tools give it:
    • Real-time data  (current time, live prices, DB queries)
    • Side effects    (write to DB, send email, call an API)
    • Computation     (run code, do math, search a vector DB)

MENTAL MODEL:
  LLM = smart brain with no hands
  Tools = hands

  The brain decides what to do.
  The hands actually do it.
"""


# ══════════════════════════════════════════════════════════════════════════════
# 2. AGENT LOOP
# ══════════════════════════════════════════════════════════════════════════════
"""
WHAT IT IS:
  The loop that keeps running until the LLM produces a final answer
  instead of another tool call.

THE LOOP:

  User: "What's my skill gap for ML Engineer and save a study plan?"

  ┌──────────────────────────────────────────────────────────────┐
  │  TURN 1                                                      │
  │  LLM thinks: I need their profile first                      │
  │  → calls: get_user_profile()                                 │
  │  ← result: { role: SDE2, skills: [Python, FastAPI, ...] }   │
  ├──────────────────────────────────────────────────────────────┤
  │  TURN 2                                                      │
  │  LLM thinks: now compute the gap                             │
  │  → calls: evaluate_skill_gap("ML Engineer")                  │
  │  ← result: { gaps: [PyTorch, MLOps, statistics], ... }      │
  ├──────────────────────────────────────────────────────────────┤
  │  TURN 3                                                      │
  │  LLM thinks: now save the plan                               │
  │  → calls: save_note("ML Study Plan", "1. PyTorch...")        │
  │  ← result: { status: saved, note_id: 1 }                    │
  ├──────────────────────────────────────────────────────────────┤
  │  TURN 4                                                      │
  │  LLM thinks: I have everything, produce final answer         │
  │  → returns: "Your gap for ML Engineer is PyTorch, MLOps..."  │
  │  LOOP ENDS                                                   │
  └──────────────────────────────────────────────────────────────┘

  3 tool calls, 1 final answer, all in a single agent.run_sync() call.

SINGLE LLM CALL vs AGENT LOOP:

  Single call:  user → LLM → answer
                Simple, but LLM can only use training knowledge.

  Agent loop:   user → LLM → tool → LLM → tool → LLM → answer
                Complex, but LLM can act in the real world.

THE STOP CONDITION:
  The loop ends when the LLM returns plain text instead of a tool call.
  There's also a max_steps safeguard to prevent infinite loops.
"""


# ══════════════════════════════════════════════════════════════════════════════
# 3. MEMORY
# ══════════════════════════════════════════════════════════════════════════════
"""
WHAT IT IS:
  An LLM call is stateless by default — each call knows nothing about
  previous ones. "Memory" is how we fake statefulness.

THREE TYPES IN PRACTICE:

  ┌─────────────────┬──────────────────────────────┬──────────────────────┐
  │ Type            │ How                          │ In our agent         │
  ├─────────────────┼──────────────────────────────┼──────────────────────┤
  │ In-context      │ Pass message history in every│ message_history=[]   │
  │ (short-term)    │ call. Limited by token window│ that grows each turn │
  ├─────────────────┼──────────────────────────────┼──────────────────────┤
  │ Injected        │ Structured data via deps=    │ UserProfile()        │
  │ (long-term)     │ Always available, no tokens  │ injected every run   │
  ├─────────────────┼──────────────────────────────┼──────────────────────┤
  │ External        │ DB, files, vector store      │ notes.json via       │
  │ (persistent)    │ Survives restarts             │ save_note tool       │
  └─────────────────┴──────────────────────────────┴──────────────────────┘

SHORT-TERM MEMORY (in-context):
  history = []
  result = agent.run_sync("hi", message_history=history)
  history.extend(result.new_messages())  # ← append new turns

  result = agent.run_sync("what did I just say?", message_history=history)
  # LLM can now see the previous "hi" ↑

  Cost: every message costs tokens. Long conversations get expensive.
  Solution: trim history, summarise old turns, or use a vector store.

LONG-TERM MEMORY (deps injection):
  # UserProfile is always available inside any tool via ctx.deps
  # It never ages out, never costs extra tokens to "recall"
  # It's not in the message history — it's injected at the framework level

  This is why PydanticAI's deps pattern is powerful:
  structured facts about the user live outside the chat window.

EXTERNAL MEMORY (tools + storage):
  # The save_note / list_notes tools write to disk.
  # This survives process restarts — real persistence.
  # In production you'd swap notes.json for Postgres or a vector DB.

THE KEY INSIGHT:
  "Memory" in agents is just data management with extra steps.
  Nothing magical — you're choosing where to store state and
  how to make it available to the LLM at the right time.
"""


# ══════════════════════════════════════════════════════════════════════════════
# PUTTING IT TOGETHER
# ══════════════════════════════════════════════════════════════════════════════
"""
  ┌─────────────────────────────────────────────────────────┐
  │                     agent.run_sync()                    │
  │                                                         │
  │  Long-term memory ──► UserProfile (deps)                │
  │  Short-term memory ──► message_history                  │
  │                           │                             │
  │                    ┌──────▼──────┐                      │
  │                    │     LLM     │                      │
  │                    └──────┬──────┘                      │
  │                tool_call? │ final_text?                 │
  │                     ┌─────┘                             │
  │              ┌──────▼──────┐                            │
  │              │    Tool     │ ← Python function          │
  │              │  Execution  │ ← can write to DB, files   │
  │              └──────┬──────┘   (external memory)        │
  │                     │ result                            │
  │              back to LLM  (agent loop continues)        │
  └─────────────────────────────────────────────────────────┘

  These 3 concepts are the foundation of every production agent.
  Everything else (multi-agent, workflows, orchestration) is just
  these 3 ideas composed together in different ways.
"""
