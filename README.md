# PydanticAI Agent — Tool Calling · Agent Loop · Memory

## Setup
```bash
pip install -r requirements.txt
```

`.env` file (same as your resume-rag project):
```
GROQ_API_KEY=gsk_...
```

## Run
```bash
python agent.py
```

## Files
| File | Purpose |
|---|---|
| `agent.py` | Runnable agent — all 3 concepts in one file |
| `CONCEPTS.py` | Read-only explainers with ASCII diagrams |

## Try these prompts
```
What's my skill gap for AI Engineer?
What's my skill gap for Staff Engineer?
Save a note: study LangGraph after finishing PydanticAI
Show my notes
What time is it?
Tell me about my background
```

## What each prompt exercises
| Prompt | Concept |
|---|---|
| "Tell me about my background" | Tool calling → `get_user_profile` |
| "Skill gap for AI Engineer" | Loop → profile tool + gap tool (2 calls) |
| "Save a note and show my notes" | External memory + multiple tools |
| Multi-turn conversation | Short-term memory via message_history |
| UserProfile always available | Long-term memory via deps |
