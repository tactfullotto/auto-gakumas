<#
.SYNOPSIS
    Build AutoGakumas native Windows desktop launcher (and optional Rust wheel + portable bundle).
.DESCRIPTION
    PowerShell 5.1 compatible build script for Stage 3:
    1. Auto-locates Python 3.12 and prepends %USERPROFILE%\.cargo\bin to PATH.
    2. Unless -SkipWheel is set, builds and installs the rust_sim release wheel via maturin.
    3. Builds desktop_app in release mode and copies desktop_app\target\release\AutoGakumas.exe
       to the repository root AutoGakumas.exe.
    4. When -BundlePortable is set, stages a clean standalone folder at dist\AutoGakumas-win64\
       excluding demo/state, __pycache__, debug_live_*, *.log, and *.csv.
#>
param(
    [switch]$SkipWheel,
    [switch]$BundlePortable,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# 1. Prepend Cargo bin directory to PATH
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $CargoBin) {
    $pathEntries = ($env:PATH -split ";") | Where-Object { $_ -ne "" }
    if ($pathEntries -notcontains $CargoBin) {
        $env:PATH = "$CargoBin;$env:PATH"
    }
}

# 2. Resolve Python 3.12+ executable dynamically (no hardcoded username)
$CandidatePythons = New-Object System.Collections.Generic.List[string]
if (-not [string]::IsNullOrWhiteSpace($PythonExe)) {
    if (-not (Test-Path $PythonExe)) {
        throw "Specified -PythonExe does not exist: $PythonExe"
    }
    $CandidatePythons.Add((Resolve-Path $PythonExe).Path)
} else {
    if (-not [string]::IsNullOrWhiteSpace($env:AUTOGAKUMAS_PYTHON)) {
        $CandidatePythons.Add($env:AUTOGAKUMAS_PYTHON.Trim())
    }
    $CandidatePythons.Add((Join-Path $RepoRoot "runtime\python\python.exe"))
    $CandidatePythons.Add((Join-Path $RepoRoot ".venv\Scripts\python.exe"))
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $CandidatePythons.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"))
        $CandidatePythons.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"))
    }
    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        try {
            $pyRes = & $pyLauncher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($pyRes)) {
                $CandidatePythons.Add($pyRes.Trim())
            }
        } catch { }
    }
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $pyCmd -and $pyCmd.Source -notlike "*WindowsApps*") {
        $CandidatePythons.Add($pyCmd.Source)
    }
}

$ResolvedPython = ""
foreach ($cand in $CandidatePythons) {
    if (-not [string]::IsNullOrWhiteSpace($cand) -and (Test-Path -LiteralPath $cand)) {
        & $cand -c "import sys; assert sys.version_info >= (3, 11)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $ResolvedPython = (Resolve-Path -LiteralPath $cand).Path
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($ResolvedPython)) {
    throw "Could not find a usable Python 3.11+ interpreter (checked .venv, LOCALAPPDATA Python312, py -3.12, and PATH)."
}

Write-Host "[AutoGakumas Build] RepoRoot : $RepoRoot"
Write-Host "[AutoGakumas Build] Python   : $ResolvedPython"
& $ResolvedPython --version
if ($LASTEXITCODE -ne 0) {
    throw "Failed to execute Python interpreter: $ResolvedPython"
}

$cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
if ($null -eq $cargoCmd) {
    throw "cargo not found on PATH (checked $CargoBin)."
}
& cargo --version
if ($LASTEXITCODE -ne 0) {
    throw "Failed to execute cargo."
}

# 3. Build & install rust_sim PyO3 release wheel unless -SkipWheel
if (-not $SkipWheel) {
    $RustSimDir = Join-Path $RepoRoot "rust_sim"
    $WheelsDir = Join-Path $RustSimDir "target\wheels"
    Write-Host "[AutoGakumas Build] Building rust_sim release wheel via maturin..."
    Push-Location $RustSimDir
    try {
        & $ResolvedPython -m maturin build --release -i $ResolvedPython
        if ($LASTEXITCODE -ne 0) {
            throw "maturin build --release failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    if (-not (Test-Path $WheelsDir)) {
        throw "Expected wheel output directory not found: $WheelsDir"
    }
    $LatestWheel = Get-ChildItem -Path $WheelsDir -Filter "*.whl" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -eq $LatestWheel) {
        throw "No .whl file found in $WheelsDir"
    }

    Write-Host "[AutoGakumas Build] Installing wheel: $($LatestWheel.FullName)"
    & $ResolvedPython -m pip install --force-reinstall --no-deps $LatestWheel.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "pip install of $($LatestWheel.FullName) failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "[AutoGakumas Build] -SkipWheel set; skipping rust_sim wheel build."
}

# Stage latest built rust_sim wheel into <RepoRoot>\wheels\ for offline auto-env provisioning
$RustWheelsDir = Join-Path $RepoRoot "rust_sim\target\wheels"
$StagedWheelsDir = Join-Path $RepoRoot "wheels"
if (Test-Path $RustWheelsDir) {
    $LatestStagedWheel = Get-ChildItem -Path $RustWheelsDir -Filter "gakumas_sim_rs-*.whl" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -ne $LatestStagedWheel) {
        New-Item -ItemType Directory -Path $StagedWheelsDir -Force | Out-Null
        Get-ChildItem -Path $StagedWheelsDir -Filter "gakumas_sim_rs-*.whl" -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ne $LatestStagedWheel.Name } |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Copy-Item -Path $LatestStagedWheel.FullName -Destination (Join-Path $StagedWheelsDir $LatestStagedWheel.Name) -Force
        Write-Host "[AutoGakumas Build] Staged wheel -> wheels\$($LatestStagedWheel.Name)"
    }
}

# Ensure dedicated logs/ and configs/ subfolders exist
New-Item -ItemType Directory -Path (Join-Path $RepoRoot "logs") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $RepoRoot "configs") -Force | Out-Null

# 4. Build native desktop_app release binary
$DesktopManifest = Join-Path $RepoRoot "desktop_app\Cargo.toml"
if (-not (Test-Path $DesktopManifest)) {
    throw "desktop_app Cargo.toml not found: $DesktopManifest"
}

Write-Host "[AutoGakumas Build] Building desktop_app release binary..."
& cargo build --release --manifest-path $DesktopManifest
if ($LASTEXITCODE -ne 0) {
    throw "cargo build --release failed with exit code $LASTEXITCODE"
}

$BuiltExe = Join-Path $RepoRoot "desktop_app\target\release\AutoGakumas.exe"
if (-not (Test-Path $BuiltExe)) {
    throw "Built binary not found: $BuiltExe"
}

$RootExe = Join-Path $RepoRoot "AutoGakumas.exe"
Copy-Item -Path $BuiltExe -Destination $RootExe -Force
$ExeInfo = Get-Item $RootExe
Write-Host "[AutoGakumas Build] Copied -> $RootExe ($($ExeInfo.Length) bytes)"

# 5. Optional clean standalone portable staging
if ($BundlePortable) {
    $StageRoot = Join-Path $RepoRoot "dist\AutoGakumas-win64"
    Write-Host "[AutoGakumas Build] Staging portable bundle -> $StageRoot"
    if (Test-Path $StageRoot) {
        Remove-Item -Path $StageRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StageRoot -Force | Out-Null

    foreach ($singleFile in @("AutoGakumas.exe", "gakumas_library.db", "manifest.json", "setup_env.bat")) {
        $srcFile = Join-Path $RepoRoot $singleFile
        if (-not (Test-Path $srcFile)) {
            throw "Required bundle file missing: $srcFile"
        }
        Copy-Item -Path $srcFile -Destination (Join-Path $StageRoot $singleFile) -Force
    }

    # Include setup_env.ps1 and prebuilt wheels for one-click auto environment setup
    $StageScriptsDir = Join-Path $StageRoot "scripts"
    New-Item -ItemType Directory -Path $StageScriptsDir -Force | Out-Null
    Copy-Item -Path (Join-Path $RepoRoot "scripts\setup_env.ps1") -Destination (Join-Path $StageScriptsDir "setup_env.ps1") -Force

    if (Test-Path $StagedWheelsDir) {
        $StageWheelsDir = Join-Path $StageRoot "wheels"
        New-Item -ItemType Directory -Path $StageWheelsDir -Force | Out-Null
        Get-ChildItem -Path $StagedWheelsDir -Filter "*.whl" | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination (Join-Path $StageWheelsDir $_.Name) -Force
        }
    }

    # Create clean empty logs/ and configs/ subfolders inside portable bundle
    New-Item -ItemType Directory -Path (Join-Path $StageRoot "logs") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $StageRoot "configs") -Force | Out-Null

    $DirsToCopy = @("demo", "cards", "drinks", "p_items", "reference")
    foreach ($dirName in $DirsToCopy) {
        $srcDir = Join-Path $RepoRoot $dirName
        if (-not (Test-Path $srcDir)) {
            throw "Required bundle directory missing: $srcDir"
        }
        $dstDir = Join-Path $StageRoot $dirName
        $roboArgs = @(
            $srcDir,
            $dstDir,
            "/E",
            "/NFL", "/NDL", "/NJH", "/NJS", "/NP",
            "/XD", "__pycache__", ".pytest_cache", "debug_live_*", (Join-Path $RepoRoot "demo\state"), (Join-Path $RepoRoot "demo\tests"), (Join-Path $RepoRoot "demo\cache"),
            "/XF", "*.log", "*.csv", "*.pyc", "*.pyo", "*.db-shm", "*.db-wal"
        )
        & robocopy @roboArgs | Out-Null
        if ($LASTEXITCODE -ge 8) {
            throw "robocopy failed for '$dirName' with exit code $LASTEXITCODE"
        }
    }

    # Double-check forbidden artifacts are absent from staged bundle
    $StagedState = Join-Path $StageRoot "demo\state"
    if (Test-Path $StagedState) {
        Remove-Item -Path $StagedState -Recurse -Force
    }
    Write-Host "[AutoGakumas Build] Portable bundle ready at $StageRoot"
}

# Final invariant check: never create demo/state
if (Test-Path (Join-Path $RepoRoot "demo\state")) {
    throw "Invariant violated: demo/state exists!"
}

Write-Host "[AutoGakumas Build] Done."
exit 0
