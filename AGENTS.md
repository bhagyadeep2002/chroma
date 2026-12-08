# Agent instructions

Read this file at the start of every session and follow it throughout the work.

## Engineering decisions

- Ask the user to approve every architectural and engineering decision before
  implementing it. Use prior explicit approvals for decisions the user has
  already made. Record approved decisions in `PROJECT_CONTEXT.MD`.
- Explain the tradeoffs of the user's proposed approach. If a more efficient
  solution is available, present it alongside the proposal and explain what
  each option gains and costs before asking for a decision.
- The planned application uses FastAPI and targets Cloudflare's Free plan.
  Model inference and LUT application must run on the user's device.
- Give each database table its own `models/<model_name>.py` file. Put that
  model's request and response schemas in `schemas/<model_name>.py`.

## Project context

- Keep `PROJECT_CONTEXT.MD` as the concise, current record of the project's purpose, structure, technology choices, important decisions, and relevant implementation state.
- Read `PROJECT_CONTEXT.MD` before making project changes.
- After a change that makes the context inaccurate or incomplete, update or rewrite `PROJECT_CONTEXT.MD` in the same task so it reflects the resulting project state. Do not preserve obsolete details just to retain history; use Git history for that.
- Keep the context factual. Mark unknown information as unknown instead of guessing.

## Git and completed changes

- Ensure the project is a Git repository; initialize Git if it is not already initialized.
- Commit every completed change before ending the task. Include the corresponding context update in that commit when the change affects project context.
- Review `git status` and the staged diff before committing. Stage and commit only files belonging to the completed change; preserve unrelated user changes.
- Do not amend or rewrite existing commits unless explicitly asked.
