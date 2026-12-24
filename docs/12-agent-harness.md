# 12 — Agent Harness (how we build this project with AI)

Agent = Model + Harness. The loop is **think → act → observe**. Each part of the harness maps to a file or tool in this repo.

| Harness part | Purpose | In this repo |
|---|---|---|
| **Context & memory** | What the agent knows | `AGENTS.md` (rules, commands, conventions), `docs/00–11` (the spec), skills in `.agents/skills/` (later: e.g. add-model-adapter) |
| **Tools** | What the agent may do | Read/Edit files, shell (`pytest`, `ruff`, `docker`, `git`), scripts in `scripts/` (run adapter on sample PDF, evaluate) |
| **Orchestration** | Roles and order of work | **Planner** (turn a milestone in `10` into tasks) → **Generator** (implement one task) → **Evaluator** (check against `11` acceptance criteria) |
| **Verification** | Check results | Unit tests, model regression eval (field F1 vs notebook baseline), lint/type-check, stop hook = "tests must pass before a task is done" |
| **Observability** | History of steps | `review.md` (what changed and why, per task), `runs.csv` (each eval run: date, model, commit, F1, latency), **Git** (one commit per step) |
| **Guardrails** | What must not happen | See below |

## Guardrails
- Never commit `.env`, secrets, `model weight/`, or customer invoices (`.gitignore` enforces this).
- Never run destructive commands (`git push --force`, `rm -rf`, dropping DB tables) without approval.
- Only call external services (Supabase, Render, Modal) with the dev/staging keys; production only via CI.
- Model outputs are data, never executed (see 07).
- Pushes to `main` go through CI (lint + tests) once GitHub is connected.

## Working loop per task
1. **Plan** — pick the next item from `10`; write 3–6 sub-tasks and acceptance checks.
2. **Generate** — implement one sub-task on a small diff.
3. **Verify** — run tests/lint; for model code, run `scripts/eval.py` on the fixed sample set.
4. **Record** — append a row to `runs.csv`, add a short entry to `review.md`.
5. **Commit** — one commit per step, message `type: summary` (`feat`, `fix`, `docs`, `test`, `chore`).

## `runs.csv` columns
`timestamp, commit, task, model, dataset, field_f1, bbox_iou, latency_p95_ms, status, notes`

## `review.md` entry template
```
## <date> — <task>
- Goal:
- Changes (files):
- Verification (commands + results):
- Open issues / next:
```
