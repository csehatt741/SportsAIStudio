# Sets up the dev environment for this checkout (main clone or any worktree).
# Idempotent: safe to re-run after pulling or switching branches.
$ErrorActionPreference = 'Stop'
Set-Location (git rev-parse --show-toplevel)

Write-Host '==> Frontend: pnpm install' -ForegroundColor Cyan
# Run from inside app/frontend so Corepack picks up its packageManager pin
# (with --dir, Corepack resolves the version from the current directory instead).
Push-Location app/frontend
pnpm install --frozen-lockfile
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { throw 'Frontend pnpm install failed' }

Write-Host '==> Launcher: pnpm install' -ForegroundColor Cyan
Push-Location app/launcher
pnpm install --frozen-lockfile
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { throw 'Launcher pnpm install failed' }

Write-Host '==> Backend: uv sync' -ForegroundColor Cyan
if (-not (Test-Path .venv)) {
    uv venv .venv --python 3.12 --prompt sportsai
    if ($LASTEXITCODE -ne 0) { throw 'uv venv failed' }
}
# --all-packages: install every workspace member (core, app) into the shared .venv
# --locked: fail instead of silently re-resolving if uv.lock is out of date with pyproject.toml
uv sync --locked --all-packages --extra tensorrt
if ($LASTEXITCODE -ne 0) { throw 'uv sync failed' }

Write-Host '==> Done. Activate with: .\.venv\Scripts\Activate.ps1' -ForegroundColor Green
