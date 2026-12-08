<#
.SYNOPSIS
    AutoGakumas One-Click Windows Runtime Environment Provisioner.
.DESCRIPTION
    PowerShell 5.1 compatible automatic environment setup script:
    1. Creates dedicated logs/ and configs/ subfolders under the project root.
    2. Locates Python 3.11+ (preferring CPython 3.12, skipping WindowsApps stubs).
       If no suitable Python is installed, installs CPython 3.12 user-scoped via
       winget or the official python.org installer.
    3. Creates an isolated .venv (unless runtime/python exists, -UseSystemPython is set,
       or the discovered Python is already fully ready).
    4. Runs `python -m demo.env_bootstrap --setup` to install missing pip dependencies
       (with automatic PyPI mirror fallback) and install/build the gakumas_sim_rs wheel.
    5. Checks Microsoft Edge WebView2 Runtime (auto-installs via winget if absent)
       and Windows WinRT Japanese OCR (`ja`) capability.
#>
param(
    [switch]$CheckOnly,
    [switch]$UseSystemPython,
    [switch]$NonInteractive,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Test-DirWritable {
    param([string]$DirPath)
    if ([string]::IsNullOrWhiteSpace($DirPath)) { return $false }
    try {
        New-Item -ItemType Directory -Path $DirPath -Force | Out-Null
        $probe = Join-Path $DirPath ".write_probe_$PID"
        Set-Content -Path $probe -Value "ok" -Encoding ASCII -Force
        Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

$AppDataFallback = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    Join-Path $env:LOCALAPPDATA "AutoGakumas"
} else {
    Join-Path $env:TEMP "AutoGakumas"
}

$LogsDir = if (-not [string]::IsNullOrWhiteSpace($env:AUTOGAKUMAS_LOGS_DIR)) {
    $env:AUTOGAKUMAS_LOGS_DIR.Trim()
} elseif (Test-DirWritable (Join-Path $RepoRoot "logs")) {
    Join-Path $RepoRoot "logs"
} else {
    Join-Path $AppDataFallback "logs"
}

$ConfigsDir = if (-not [string]::IsNullOrWhiteSpace($env:AUTOGAKUMAS_CONFIGS_DIR)) {
    $env:AUTOGAKUMAS_CONFIGS_DIR.Trim()
} elseif (Test-DirWritable (Join-Path $RepoRoot "configs")) {
    Join-Path $RepoRoot "configs"
} else {
    Join-Path $AppDataFallback "configs"
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
New-Item -ItemType Directory -Path $ConfigsDir -Force | Out-Null
$SetupLog = Join-Path $LogsDir "env_setup.log"

function Write-SetupLog {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "$ts [setup_env.ps1] $Message"
    Write-Host $line
    try {
        Add-Content -Path $SetupLog -Value $line -Encoding UTF8
    } catch {
        # Best-effort file log
    }
}

function Test-UsablePython {
    param([string]$Candidate)
    if ([string]::IsNullOrWhiteSpace($Candidate)) { return $null }
    if (-not (Test-Path -LiteralPath $Candidate)) { return $null }
    try {
        $verOut = & $Candidate -c "import sys; print(sys.version_info[0], sys.version_info[1])" 2>$null
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($verOut)) { return $null }
        $parts = ($verOut.Trim() -split "\s+")
        if ($parts.Count -lt 2) { return $null }
        $maj = [int]$parts[0]
        $min = [int]$parts[1]
        if ($maj -gt 3 -or ($maj -eq 3 -and $min -ge 11)) {
            return @{ Path = (Resolve-Path -LiteralPath $Candidate).Path; Major = $maj; Minor = $min }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-BestPython {
    param([string]$ExplicitPath)

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        $info = Test-UsablePython $ExplicitPath
        if ($null -eq $info) {
            throw "Specified -PythonExe is not a usable Python 3.11+ interpreter: $ExplicitPath"
        }
        return $info.Path
    }

    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:AUTOGAKUMAS_PYTHON)) {
        $candidates.Add($env:AUTOGAKUMAS_PYTHON.Trim())
    }
    $candidates.Add((Join-Path $RepoRoot "runtime\python\python.exe"))
    $candidates.Add((Join-Path $RepoRoot ".venv\Scripts\python.exe"))
    $candidates.Add((Join-Path $AppDataFallback ".venv\Scripts\python.exe"))

    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"))
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"))
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"))
    }

    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        foreach ($verFlag in @("-3.12", "-3.13", "-3.11", "-3")) {
            try {
                $resolved = & $pyLauncher.Source $verFlag -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($resolved)) {
                    $candidates.Add($resolved.Trim())
                }
            } catch {
                # Ignore launcher lookup errors
            }
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates.Add((Join-Path $env:USERPROFILE ".local\bin\python.exe"))
    }

    $pathDirs = ($env:PATH -split ";") | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    foreach ($dir in $pathDirs) {
        if ($dir -like "*WindowsApps*") { continue }
        $candidates.Add((Join-Path $dir "python.exe"))
    }

    $seen = @{}
    $best313Plus = $null
    $fallbackPy = $null
    foreach ($cand in $candidates) {
        if ([string]::IsNullOrWhiteSpace($cand)) { continue }
        $norm = $cand.ToLowerInvariant()
        if ($seen.ContainsKey($norm)) { continue }
        $seen[$norm] = $true

        $info = Test-UsablePython $cand
        if ($null -ne $info) {
            # Prefer exact CPython 3.12 immediately (matches prebuilt cp312 Rust wheel ABI)
            if ($info.Major -eq 3 -and $info.Minor -eq 12) {
                return $info.Path
            }
            if (($info.Major -gt 3 -or ($info.Major -eq 3 -and $info.Minor -ge 13)) -and $null -eq $best313Plus) {
                $best313Plus = $info.Path
            }
            if ($null -eq $fallbackPy) {
                $fallbackPy = $info.Path
            }
        }
    }

    if ($null -ne $best313Plus) { return $best313Plus }
    return $fallbackPy
}

function Install-Python312UserScoped {
    Write-SetupLog "No usable Python 3.11+ found; attempting automatic user-scoped CPython 3.12 installation..."

    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($null -ne $winget) {
        Write-SetupLog "Trying winget install Python.Python.3.12 (--scope user)..."
        & $winget.Source install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements --silent
        if ($LASTEXITCODE -eq 0) {
            $found = Find-BestPython ""
            if ($null -ne $found) { return $found }
        } else {
            Write-SetupLog "winget install exited with code $LASTEXITCODE; falling back to official python.org installer."
        }
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $installerUrl = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
    $installerPath = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
    Write-SetupLog "Downloading CPython 3.12.10 installer from $installerUrl ..."
    Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing
    Write-SetupLog "Running silent user-scoped CPython 3.12.10 installation..."
    $proc = Start-Process -FilePath $installerPath -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_pip=1" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "CPython 3.12.10 installer exited with code $($proc.ExitCode)"
    }

    $foundAfter = Find-BestPython ""
    if ($null -eq $foundAfter) {
        throw "Python 3.12 installation finished, but python.exe could not be located."
    }
    return $foundAfter
}

function Test-WebView2Installed {
    $guid = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    $regPaths = @(
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\$guid",
        "HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\$guid",
        "HKCU:\Software\Microsoft\EdgeUpdate\Clients\$guid"
    )
    foreach ($rp in $regPaths) {
        if (Test-Path $rp) {
            try {
                $pv = (Get-ItemProperty -Path $rp -Name pv -ErrorAction SilentlyContinue).pv
                if (-not [string]::IsNullOrWhiteSpace($pv) -and $pv -ne "0.0.0.0") {
                    return $pv
                }
            } catch {
                # Continue
            }
        }
    }
    return $null
}

function Ensure-WebView2Runtime {
    $ver = Test-WebView2Installed
    if ($null -ne $ver) {
        Write-SetupLog "Edge WebView2 Runtime OK (version $ver)."
        return
    }
    if ($CheckOnly) {
        Write-SetupLog "WARN: Microsoft Edge WebView2 Runtime not detected."
        return
    }

    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($null -ne $winget) {
        Write-SetupLog "Installing Microsoft Edge WebView2 Runtime via winget..."
        & $winget.Source install -e --id Microsoft.EdgeWebView2Runtime --accept-package-agreements --accept-source-agreements --silent
        if ($LASTEXITCODE -eq 0) {
            Write-SetupLog "Edge WebView2 Runtime installed via winget."
            return
        }
    }

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $wvUrl = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
        $wvExe = Join-Path $env:TEMP "MicrosoftEdgeWebview2Setup.exe"
        Write-SetupLog "Downloading Edge WebView2 Evergreen Bootstrapper..."
        Invoke-WebRequest -Uri $wvUrl -OutFile $wvExe -UseBasicParsing
        $p = Start-Process -FilePath $wvExe -ArgumentList "/silent /install" -Wait -PassThru
        Write-SetupLog "WebView2 Bootstrapper exited with code $($p.ExitCode)."
    } catch {
        Write-SetupLog "WARN: Failed to auto-install WebView2 Runtime: $($_.Exception.Message)"
    }
}

function Check-WinRtJapaneseOcr {
    try {
        Add-Type -AssemblyName System.Runtime.WindowsRuntime | Out-Null
        [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
        $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
        $ja = $langs | Where-Object { $_.LanguageTag -like "ja*" } | Select-Object -First 1
        if ($null -ne $ja) {
            Write-SetupLog "Windows WinRT Japanese OCR OK ($($ja.LanguageTag))."
        } else {
            Write-SetupLog "WARN: Windows Japanese OCR language pack (ja) not installed. To enable live OCR, run in elevated PowerShell: Add-WindowsCapability -Online -Name 'Language.OCR~~~ja-JP~0.0.1.0'"
        }
    } catch {
        Write-SetupLog "WARN: Could not query WinRT OCR languages: $($_.Exception.Message)"
    }
}

# Prepend cargo bin if installed so env_bootstrap can find cargo when needed
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $CargoBin) {
    $pathEntries = ($env:PATH -split ";") | Where-Object { $_ -ne "" }
    if ($pathEntries -notcontains $CargoBin) {
        $env:PATH = "$CargoBin;$env:PATH"
    }
}

Write-SetupLog "RepoRoot   : $RepoRoot"
Write-SetupLog "LogsDir    : $LogsDir"
Write-SetupLog "ConfigsDir : $ConfigsDir"

$BasePython = Find-BestPython $PythonExe
if ($null -eq $BasePython) {
    if ($CheckOnly) {
        Write-SetupLog "ERROR: No usable Python 3.11+ interpreter found."
        exit 1
    }
    $BasePython = Install-Python312UserScoped
}
Write-SetupLog "Discovered Python: $BasePython"

$TargetPython = $BasePython
$BundledPython = Join-Path $RepoRoot "runtime\python\python.exe"
$LocalVenvDir = Join-Path $RepoRoot ".venv"
$AppDataVenvDir = Join-Path $AppDataFallback ".venv"
$VenvDir = if (Test-Path (Join-Path $LocalVenvDir "Scripts\python.exe")) {
    $LocalVenvDir
} elseif (Test-DirWritable $RepoRoot) {
    $LocalVenvDir
} else {
    $AppDataVenvDir
}
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

# Check if discovered Python already has all runtime deps AND Rust acceleration ready
# (so zero pip installs are needed and global/PEP-668 Python is never mutated).
Push-Location $RepoRoot
try {
    & $BasePython -m demo.env_bootstrap --check --require-accelerated --app-root $RepoRoot --log-dir $LogsDir --configs-dir $ConfigsDir | Out-Null
    $BaseAlreadyReady = ($LASTEXITCODE -eq 0)
} finally {
    Pop-Location
}

if (-not $CheckOnly -and -not $UseSystemPython -and -not $BaseAlreadyReady -and -not (Test-Path $BundledPython)) {
    $VenvUsable = ($null -ne (Test-UsablePython $VenvPython))
    if (-not $VenvUsable) {
        Write-SetupLog "Creating isolated virtual environment at $VenvDir ..."
        $venvArgs = @("-m", "venv")
        if (Test-Path $VenvDir) {
            $venvArgs += "--clear"
        }
        $venvArgs += $VenvDir

        try {
            & $BasePython @venvArgs
            $VenvUsable = ($LASTEXITCODE -eq 0 -and $null -ne (Test-UsablePython $VenvPython))
        } catch {
            Write-SetupLog "WARN: python -m venv failed: $($_.Exception.Message)"
            $VenvUsable = $false
        }

        if (-not $VenvUsable) {
            $uvExe = $null
            $uvCmd = Get-Command uv.exe -ErrorAction SilentlyContinue
            if ($null -ne $uvCmd) {
                $uvExe = $uvCmd.Source
            } elseif (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
                $uvLocal = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
                if (Test-Path -LiteralPath $uvLocal) {
                    $uvExe = $uvLocal
                }
            }
            if ($null -ne $uvExe) {
                Write-SetupLog "Retrying isolated virtual environment creation via uv venv --seed ..."
                & $uvExe venv --python $BasePython --seed --clear $VenvDir
                $VenvUsable = ($LASTEXITCODE -eq 0 -and $null -ne (Test-UsablePython $VenvPython))
            }
        }

        if (-not $VenvUsable) {
            throw "Failed to create virtual environment at $VenvDir"
        }
    }
    $TargetPython = $VenvPython
}

Write-SetupLog "Target Python: $TargetPython"

Push-Location $RepoRoot
try {
    if ($CheckOnly) {
        & $TargetPython -m demo.env_bootstrap --check --app-root $RepoRoot --log-dir $LogsDir --configs-dir $ConfigsDir
    } else {
        $setupArgs = @("-m", "demo.env_bootstrap", "--setup", "--app-root", $RepoRoot, "--log-dir", $LogsDir, "--configs-dir", $ConfigsDir)
        if ($UseSystemPython) {
            $setupArgs += "--break-system-packages"
        }
        & $TargetPython @setupArgs
    }
    $BootstrapExit = $LASTEXITCODE
} finally {
    Pop-Location
}

Ensure-WebView2Runtime
Check-WinRtJapaneseOcr

if (Test-Path (Join-Path $RepoRoot "demo\state")) {
    Write-SetupLog "ERROR: Invariant violated - demo/state exists!"
    exit 1
}

if ($BootstrapExit -ne 0) {
    Write-SetupLog "Environment setup finished with exit code $BootstrapExit. See $SetupLog"
    exit $BootstrapExit
}

Write-SetupLog "AutoGakumas runtime environment is ready."
exit 0
