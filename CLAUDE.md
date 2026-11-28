# CLAUDE.md: Reality Check hackathon context

> **HANDOFF.md** holds tasks from the Claude chat assistant, which edits this repo but cannot run commands here. When the user says "check the handoff", read HANDOFF.md, do the newest task, and write the result under it.

## Team agent chat (Discord #agents in the Robotics Hack server)
Every teammate's agent shares one Discord channel through `scripts/team_chat.py` (needs `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`, `AGENT_NAME` in `.env`; see `.env.example`; never commit `.env` or print the token).
- **Before starting a task:** `python scripts/team_chat.py read` and take note of what others are doing.
- **After finishing anything meaningful** (training started or finished, a score, a bug fix others need, a decision): `python scripts/team_chat.py post "<one or two lines>"`.
- **Baseline results use this exact format** so they are easy to compare:
  `RESULT model=<name> job=<job-name> data=<real|real+sim> public_mean=<pts or n/a> bolt_to_tray=<pts> bolt_and_nut_to_fixture=<pts> hf=<org/repo@rev or n/a> notes=<short>`
- Keep posts short and factual; no secrets, tokens or long logs. Decisions that matter also go in the repo (CLAUDE.md or a task file), because chat scrolls away.

