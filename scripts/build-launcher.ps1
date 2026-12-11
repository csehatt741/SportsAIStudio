# Builds the SportsAI Studio Electron Launcher Windows NSIS installer:
#   - Fetches and SHA-256-verifies pinned Windows x64 uv.exe into app/launcher/resources/bin/uv.exe
#   - Runs pnpm install, typecheck, electron-vite build, and electron-builder --win nsis
#   - Copies installer, .blockmap, and latest.yml into dist/launcher/
param(
    [string]$UvVersion = "0.8.2",
    [string]$OutDir = "dist/launcher",
    [switch]$SkipInstall,
    [switch]$UseSystemUv
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$LauncherDir = Join-Path $RepoRoot "app/launcher"
$PackageJsonPath = Join-Path $LauncherDir "package.json"
$UvBinDir = Join-Path $LauncherDir "resources/bin"
$UvExePath = Join-Path $UvBinDir "uv.exe"
$LauncherDistDir = Join-Path $LauncherDir "dist"
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }

$pkg = Get-Content -Raw -Path $PackageJsonPath | ConvertFrom-Json
$LauncherVersion = [string]$pkg.version
if (-not $LauncherVersion) {
    throw "Could not parse version from $PackageJsonPath"
}

Write-Host "==> Building SportsAI Studio Launcher v$LauncherVersion (uv $UvVersion)" -ForegroundColor Cyan

# 1. Ensure pinned uv.exe is available in app/launcher/resources/bin/uv.exe
New-Item -ItemType Directory -Path $UvBinDir -Force | Out-Null

$needsUv = $true
if (Test-Path $UvExePath) {
    $existingVer = (& $UvExePath --version 2>$null)
    if ($existingVer -match "^uv $([regex]::Escape($UvVersion))\b") {
        Write-Host "==> Reusing cached uv.exe ($existingVer)" -ForegroundColor Cyan
        $needsUv = $false
    }
}

if ($needsUv) {
    if ($UseSystemUv) {
        $sysUv = Get-Command uv.exe -ErrorAction Stop
        Write-Host "==> Copying system uv.exe from $($sysUv.Source)" -ForegroundColor Cyan
        Copy-Item -Path $sysUv.Source -Destination $UvExePath -Force
    }
    else {
        $assetName = "uv-x86_64-pc-windows-msvc.zip"
        $baseUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion"
        $zipUrl = "$baseUrl/$assetName"
        $shaUrl = "$baseUrl/$assetName.sha256"

        $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) "sportsai-uv-$UvVersion-$([System.Guid]::NewGuid().ToString('N'))"
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

        try {
            $zipPath = Join-Path $tmpDir $assetName
            $shaPath = Join-Path $tmpDir "$assetName.sha256"

            Write-Host "==> Downloading uv $UvVersion ($assetName)" -ForegroundColor Cyan
            Invoke-WebRequest -UseBasicParsing -Uri $zipUrl -OutFile $zipPath
            Invoke-WebRequest -UseBasicParsing -Uri $shaUrl -OutFile $shaPath

            $expectedHash = ((Get-Content -Raw -Path $shaPath).Trim() -split '\s+')[0].ToLowerInvariant()
            $actualHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                throw "SHA-256 mismatch for ${assetName}: expected $expectedHash, got $actualHash"
            }

            $extractDir = Join-Path $tmpDir "extract"
            Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

            $extractedUv = Get-ChildItem -Path $extractDir -Recurse -Filter "uv.exe" | Select-Object -First 1
            if (-not $extractedUv) {
                throw "uv.exe not found inside $assetName"
            }

            Copy-Item -Path $extractedUv.FullName -Destination $UvExePath -Force
            Write-Host "==> Verified and staged uv.exe at $UvExePath" -ForegroundColor Green
        }
        finally {
            Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
        }
    }
}

# 2. Install, typecheck, build, and package Electron launcher
Push-Location $LauncherDir
try {
    if (-not $SkipInstall) {
        Write-Host "==> Launcher: pnpm install --frozen-lockfile" -ForegroundColor Cyan
        pnpm install --frozen-lockfile
        if ($LASTEXITCODE -ne 0) { throw "Launcher pnpm install failed" }
    }

    Write-Host "==> Launcher: pnpm typecheck" -ForegroundColor Cyan
    pnpm typecheck
    if ($LASTEXITCODE -ne 0) { throw "Launcher typecheck failed" }

    Write-Host "==> Launcher: pnpm build" -ForegroundColor Cyan
    pnpm build
    if ($LASTEXITCODE -ne 0) { throw "Launcher build failed" }

    if (Test-Path $LauncherDistDir) {
        Remove-Item -Recurse -Force $LauncherDistDir
    }

    Write-Host "==> Launcher: electron-builder --win nsis" -ForegroundColor Cyan
    $prevAutoDiscovery = $env:CSC_IDENTITY_AUTO_DISCOVERY
    if (-not $env:WIN_CSC_LINK) {
        $env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
    }
    try {
        pnpm exec electron-builder --win nsis --publish never
        if ($LASTEXITCODE -ne 0) { throw "electron-builder failed" }
    }
    finally {
        $env:CSC_IDENTITY_AUTO_DISCOVERY = $prevAutoDiscovery
    }
}
finally {
    Pop-Location
}

# 3. Collect release artifacts into dist/launcher/
$installerName = "SportsAIStudio-Launcher-Setup-$LauncherVersion.exe"
$blockmapName = "$installerName.blockmap"
$latestYmlName = "latest.yml"

$requiredFiles = @($installerName, $blockmapName, $latestYmlName)
foreach ($name in $requiredFiles) {
    $src = Join-Path $LauncherDistDir $name
    if (-not (Test-Path $src)) {
        throw "Expected release artifact not found: $src"
    }
}

if (Test-Path $ResolvedOutDir) {
    Remove-Item -Recurse -Force $ResolvedOutDir
}
New-Item -ItemType Directory -Path $ResolvedOutDir -Force | Out-Null

foreach ($name in $requiredFiles) {
    Copy-Item -Path (Join-Path $LauncherDistDir $name) -Destination (Join-Path $ResolvedOutDir $name) -Force
}

Write-Host "==> Launcher build complete: $ResolvedOutDir" -ForegroundColor Green
foreach ($name in $requiredFiles) {
    $item = Get-Item -Path (Join-Path $ResolvedOutDir $name)
    Write-Host "    - $($item.Name) ($($item.Length) bytes)"
}
