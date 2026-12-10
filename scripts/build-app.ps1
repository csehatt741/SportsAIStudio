# Builds a releaseable sportsai-app bundle:
#   - Compiles app/frontend into app/backend/src/sportsai_app/static/
#   - Builds the sportsai-app wheel (containing backend + static frontend)
#   - Exports pinned runtime dependencies to requirements.txt (with extra index URLs)
#   - Writes app-manifest.json with file sizes and SHA-256 checksums
param(
    [string]$OutDir = "dist/app",
    [string]$MinLauncherVersion = "0.1.0",
    [switch]$SkipFrontendInstall,
    [switch]$KeepStatic,
    [switch]$Offline
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$FrontendDir = Join-Path $RepoRoot "app/frontend"
$FrontendDistDir = Join-Path $FrontendDir "dist"
$BackendPyproject = Join-Path $RepoRoot "app/backend/pyproject.toml"
$RootPyproject = Join-Path $RepoRoot "pyproject.toml"
$BackendStaticDir = Join-Path $RepoRoot "app/backend/src/sportsai_app/static"
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }

# Read app version from app/backend/pyproject.toml
$backendToml = Get-Content -Raw -Path $BackendPyproject
$versionMatch = [regex]::Match($backendToml, '(?m)^version\s*=\s*"([^"]+)"')
if (-not $versionMatch.Success) {
    throw "Could not parse version from $BackendPyproject"
}
$AppVersion = $versionMatch.Groups[1].Value

# Read requires-python (major.minor) from app/backend/pyproject.toml
$pythonVersionMatch = [regex]::Match($backendToml, '(?m)^requires-python\s*=\s*"==(\d+\.\d+)\.\*"')
$PythonVersion = if ($pythonVersionMatch.Success) { $pythonVersionMatch.Groups[1].Value } else { "3.12" }

Write-Host "==> Building sportsai-app v$AppVersion (Python $PythonVersion)" -ForegroundColor Cyan

# Prepare clean output directory
if (Test-Path $ResolvedOutDir) {
    Remove-Item -Recurse -Force $ResolvedOutDir
}
New-Item -ItemType Directory -Path $ResolvedOutDir -Force | Out-Null

# 1. Build frontend
Push-Location $FrontendDir
try {
    if (-not $SkipFrontendInstall) {
        Write-Host "==> Frontend: pnpm install --frozen-lockfile" -ForegroundColor Cyan
        pnpm install --frozen-lockfile
        if ($LASTEXITCODE -ne 0) { throw "pnpm install failed" }
    }

    Write-Host "==> Frontend: pnpm build" -ForegroundColor Cyan
    pnpm build
    if ($LASTEXITCODE -ne 0) { throw "pnpm build failed" }
}
finally {
    Pop-Location
}

if (-not (Test-Path (Join-Path $FrontendDistDir "index.html"))) {
    throw "Frontend build did not produce index.html in $FrontendDistDir"
}

# 2. Copy frontend dist into backend static/ and build wheel
try {
    Write-Host "==> Copying frontend dist into backend static/" -ForegroundColor Cyan
    if (Test-Path $BackendStaticDir) {
        Remove-Item -Recurse -Force $BackendStaticDir
    }
    Copy-Item -Recurse -Path $FrontendDistDir -Destination $BackendStaticDir

    Write-Host "==> Backend: uv build --package sportsai-app --wheel" -ForegroundColor Cyan
    $buildArgs = @("build", "--package", "sportsai-app", "--wheel", "--out-dir", $ResolvedOutDir)
    if ($Offline) { $buildArgs += "--offline" }
    & uv @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "uv build failed" }
}
finally {
    if (-not $KeepStatic -and (Test-Path $BackendStaticDir)) {
        Remove-Item -Recurse -Force $BackendStaticDir
    }
}

$wheelFile = Get-ChildItem -Path $ResolvedOutDir -Filter "sportsai_app-*.whl" | Select-Object -First 1
if (-not $wheelFile) {
    throw "No sportsai_app wheel found in $ResolvedOutDir"
}
if ($wheelFile.Name -notlike "sportsai_app-$AppVersion-*") {
    throw "Built wheel '$($wheelFile.Name)' does not match version '$AppVersion'"
}

# 3. Export pinned runtime requirements
Write-Host "==> Exporting pinned requirements.txt" -ForegroundColor Cyan
$requirementsPath = Join-Path $ResolvedOutDir "requirements.txt"
$exportArgs = @(
    "export",
    "--package", "sportsai-app",
    "--locked",
    "--no-dev",
    "--no-emit-workspace",
    "--no-hashes",
    "-o", $requirementsPath
)
if ($Offline) { $exportArgs += "--offline" }
& uv @exportArgs
if ($LASTEXITCODE -ne 0) { throw "uv export failed" }

# Prepend any [[tool.uv.index]] URLs from root pyproject.toml (explicit indexes are omitted by uv export)
$rootToml = Get-Content -Raw -Path $RootPyproject
$indexMatches = [regex]::Matches($rootToml, '(?ms)\[\[tool\.uv\.index\]\].*?^url\s*=\s*"([^"]+)"')
$extraIndexLines = @()
foreach ($m in $indexMatches) {
    $extraIndexLines += "--extra-index-url $($m.Groups[1].Value)"
}
if ($extraIndexLines.Count -gt 0) {
    $existingReqs = Get-Content -Raw -Path $requirementsPath
    $updatedReqs = ($extraIndexLines -join "`n") + "`n`n" + $existingReqs
    [System.IO.File]::WriteAllText($requirementsPath, $updatedReqs, [System.Text.UTF8Encoding]::new($false))
}

# 4. Generate app-manifest.json
Write-Host "==> Generating app-manifest.json" -ForegroundColor Cyan
$wheelHash = (Get-FileHash -Path $wheelFile.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
$reqFile = Get-Item -Path $requirementsPath
$reqHash = (Get-FileHash -Path $reqFile.FullName -Algorithm SHA256).Hash.ToLowerInvariant()

$manifest = [ordered]@{
    schema_version       = 1
    version              = $AppVersion
    python_version       = $PythonVersion
    min_launcher_version = $MinLauncherVersion
    wheel                = [ordered]@{
        file   = $wheelFile.Name
        size   = $wheelFile.Length
        sha256 = $wheelHash
    }
    requirements         = [ordered]@{
        file   = $reqFile.Name
        size   = $reqFile.Length
        sha256 = $reqHash
    }
}

$manifestPath = Join-Path $ResolvedOutDir "app-manifest.json"
$manifestJson = ($manifest | ConvertTo-Json -Depth 4) + "`n"
[System.IO.File]::WriteAllText($manifestPath, $manifestJson, [System.Text.UTF8Encoding]::new($false))

Write-Host "==> Build complete: $ResolvedOutDir" -ForegroundColor Green
Write-Host "    - $($wheelFile.Name) ($($wheelFile.Length) bytes)"
Write-Host "    - $($reqFile.Name) ($($reqFile.Length) bytes)"
Write-Host "    - app-manifest.json"
