# Project Instructions

## Keep `README.md` Up to Date

Before finishing any task that modifies code, configuration, dependencies, scripts, workflows, or repository layout, always check `README.md` and update it if any documented information has become outdated or incomplete.

### When to Update `README.md`

Review and update the relevant sections of `README.md` whenever your changes affect:

- **Features & Current Support:** New, changed, or removed user-facing capabilities (e.g., player/referee augmentation, event detection, conversational agent, desktop launcher/auto-updates, supported competitions, or video resolutions).
- **Tech Stack & Prerequisites:** Added, removed, or upgraded major frameworks, runtimes, tools, or system requirements (e.g., Python/Node versions, `uv`, `pnpm`, CUDA/PyTorch, Ollama).
- **Project Structure:** Added, renamed, moved, or removed top-level directories, packages under `app/`, scripts under `scripts/`, or GitHub workflows under `.github/workflows/`.
- **Installation & Configuration:** Changes to installer behavior, download links, runtime directories (`%LOCALAPPDATA%\SportsAIStudio\`), or environment variables (`app/backend/.env.example`, launcher config).
- **Development & Running Locally:** Changes to setup scripts, dev commands, ports, or local run flows.
- **Building & Releasing:** Changes to build scripts, build outputs, version bump locations, release tags (`app-v*`, `launcher-v*`), or release workflows.

### Guidelines

- **Skip unnecessary edits:** Do not modify `README.md` for purely internal refactors, test-only changes, or minor bug fixes that do not affect documented behavior, setup, structure, or usage.
- **Verify against the repo:** Ensure every path, command, script name, and environment variable in `README.md` matches the actual codebase.
- **Preserve style:** Match the existing structure, tone, and formatting of `README.md`.
