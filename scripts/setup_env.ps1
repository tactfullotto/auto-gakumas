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
$ProgressPreference = "SilentlyContinue"
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # Non-fatal when console handle is unavailable
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Clean-EnvPath {
    param([string]$Raw)
    if ([string]::IsNullOrWhiteSpace($Raw)) { return "" }
    # Strip invisible Unicode format/control chars (e.g. U+202A LRE copied from Explorer Security tab, U+FEFF BOM)
    $s = [regex]::Replace($Raw, '[\p{Cf}\p{Cc}]', '')
    $s = $s.Trim().Trim('"', "'").Trim()
    if ([string]::IsNullOrWhiteSpace($s)) { return "" }
    if ($s.Contains("%")) {
        try {
            $s = [Environment]::ExpandEnvironmentVariables($s)
        } catch {
            return ""
        }
        $s = $s.Trim().Trim('"', "'").Trim()
    }
    if ([string]::IsNullOrWhiteSpace($s) -or $s.Contains("%")) { return "" }
    if ($s.IndexOfAny([System.IO.Path]::GetInvalidPathChars()) -ge 0) { return "" }
    if ($s -match '[*?"<>|]') { return "" }
    return $s
}

function Join-CandidateExe {
    param([string]$Dir, [string]$ExeName)
    $clean = Clean-EnvPath $Dir
    if ([string]::IsNullOrWhiteSpace($clean)) { return "" }
    # Skip UNC network shares in PATH so offline SMB paths never hang discovery
    if ($clean.StartsWith("\\")) { return "" }
    $clean = $clean.TrimEnd("\", "/")
    if ([string]::IsNullOrWhiteSpace($clean)) { return "" }
    # For drive-rooted paths, verify the drive exists via .NET (never via PSDrive-dependent Join-Path)
    if ($clean -match '^([A-Za-z]):(\\|/|$)') {
        $driveRoot = "$($Matches[1]):\"
        try {
            if (-not [System.IO.Directory]::Exists($driveRoot)) { return "" }
        } catch {
            return ""
        }
    } elseif ($clean.Contains(":")) {
        # Reject malformed/non-standard colon prefixes (e.g. stray characters before drive letter)
        return ""
    }
    return "$clean\$ExeName"
}

function Refresh-ProcessPathFromRegistry {
    try {
        $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $parts = @()
        if (-not [string]::IsNullOrWhiteSpace($machinePath)) { $parts += $machinePath }
        if (-not [string]::IsNullOrWhiteSpace($userPath)) { $parts += $userPath }
        if ($parts.Count -gt 0) {
            $env:PATH = ($parts -join ";")
        }
    } catch {
        # Best-effort PATH refresh
    }
}

function Test-HasCompatiblePrebuiltWheel {
    param([int]$Major, [int]$Minor)
    $wheelsDir = Join-Path $RepoRoot "wheels"
    try {
        if (-not [System.IO.Directory]::Exists($wheelsDir)) { return $false }
        $abi = "cp$Major$Minor"
        $whls = Get-ChildItem -LiteralPath $wheelsDir -Filter "gakumas_sim_rs-*.whl" -ErrorAction SilentlyContinue
        foreach ($w in $whls) {
            $n = $w.Name.ToLowerInvariant()
            if ($n.Contains("win_amd64") -and ($n.Contains($abi) -or $n.Contains("abi3"))) {
                return $true
            }
        }
    } catch {
        return $false
    }
    return $false
}

function Test-CargoAvailable {
    try {
        $c = Get-Command cargo.exe -ErrorAction SilentlyContinue
        if ($null -ne $c) { return $true }
        $prof = Clean-EnvPath $env:USERPROFILE
        if (-not [string]::IsNullOrWhiteSpace($prof)) {
            if ([System.IO.File]::Exists("$prof\.cargo\bin\cargo.exe")) { return $true }
        }
    } catch {
        return $false
    }
    return $false
}

function Test-DirWritable {
    param([string]$DirPath)
    $clean = Clean-EnvPath $DirPath
    if ([string]::IsNullOrWhiteSpace($clean)) { return $false }
    try {
        New-Item -ItemType Directory -Path $clean -Force | Out-Null
        $probe = [System.IO.Path]::Combine($clean, ".write_probe_$PID")
        Set-Content -Path $probe -Value "ok" -Encoding ASCII -Force
        Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

$CleanLocalAppData = Clean-EnvPath $env:LOCALAPPDATA
$CleanTemp = Clean-EnvPath $env:TEMP
$AppDataFallback = if (-not [string]::IsNullOrWhiteSpace($CleanLocalAppData)) {
    [System.IO.Path]::Combine($CleanLocalAppData, "AutoGakumas")
} else {
    [System.IO.Path]::Combine($CleanTemp, "AutoGakumas")
}

$CleanEnvLogs = Clean-EnvPath $env:AUTOGAKUMAS_LOGS_DIR
$LogsDir = if (-not [string]::IsNullOrWhiteSpace($CleanEnvLogs)) {
    $CleanEnvLogs
} elseif (Test-DirWritable (Join-Path $RepoRoot "logs")) {
    Join-Path $RepoRoot "logs"
} else {
    [System.IO.Path]::Combine($AppDataFallback, "logs")
}

$CleanEnvConfigs = Clean-EnvPath $env:AUTOGAKUMAS_CONFIGS_DIR
$ConfigsDir = if (-not [string]::IsNullOrWhiteSpace($CleanEnvConfigs)) {
    $CleanEnvConfigs
} elseif (Test-DirWritable (Join-Path $RepoRoot "configs")) {
    Join-Path $RepoRoot "configs"
} else {
    [System.IO.Path]::Combine($AppDataFallback, "configs")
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
    $clean = Clean-EnvPath $Candidate
    if ([string]::IsNullOrWhiteSpace($clean)) { return $null }
    try {
        if (-not [System.IO.File]::Exists($clean)) { return $null }
        $verOut = & $clean -c "import sys; print(sys.version_info[0], sys.version_info[1])" 2>$null
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($verOut)) { return $null }
        $parts = ($verOut.Trim() -split "\s+")
        if ($parts.Count -lt 2) { return $null }
        $maj = [int]$parts[0]
        $min = [int]$parts[1]
        if ($maj -gt 3 -or ($maj -eq 3 -and $min -ge 11)) {
            return @{ Path = [System.IO.Path]::GetFullPath($clean); Major = $maj; Minor = $min }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-BestPython {
    param([string]$ExplicitPath)

    $cleanExplicit = Clean-EnvPath $ExplicitPath
    if (-not [string]::IsNullOrWhiteSpace($cleanExplicit)) {
        $info = Test-UsablePython $cleanExplicit
        if ($null -eq $info) {
            throw "Specified -PythonExe is not a usable Python 3.11+ interpreter: $cleanExplicit"
        }
        return $info.Path
    }

    $candidates = New-Object System.Collections.Generic.List[string]
    $cleanEnvPy = Clean-EnvPath $env:AUTOGAKUMAS_PYTHON
    if (-not [string]::IsNullOrWhiteSpace($cleanEnvPy)) {
        $candidates.Add($cleanEnvPy)
    }
    $candidates.Add((Join-Path $RepoRoot "runtime\python\python.exe"))
    $candidates.Add((Join-Path $RepoRoot ".venv\Scripts\python.exe"))
    $candidates.Add(([System.IO.Path]::Combine($AppDataFallback, ".venv\Scripts\python.exe")))

    if (-not [string]::IsNullOrWhiteSpace($CleanLocalAppData)) {
        $candidates.Add(([System.IO.Path]::Combine($CleanLocalAppData, "Programs\Python\Python312\python.exe")))
        $candidates.Add(([System.IO.Path]::Combine($CleanLocalAppData, "Programs\Python\Python313\python.exe")))
        $candidates.Add(([System.IO.Path]::Combine($CleanLocalAppData, "Programs\Python\Python311\python.exe")))
    }

    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        foreach ($verFlag in @("-3.12", "-3.13", "-3.11", "-3")) {
            try {
                $resolved = & $pyLauncher.Source $verFlag -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($resolved)) {
                    $cleanRes = Clean-EnvPath $resolved
                    if (-not [string]::IsNullOrWhiteSpace($cleanRes)) {
                        $candidates.Add($cleanRes)
                    }
                }
            } catch {
                # Ignore launcher lookup errors
            }
        }
    }

    $cleanUserProfile = Clean-EnvPath $env:USERPROFILE
    if (-not [string]::IsNullOrWhiteSpace($cleanUserProfile)) {
        $candidates.Add(([System.IO.Path]::Combine($cleanUserProfile, ".local\bin\python.exe")))
    }

    $pathDirs = ($env:PATH -split ";") | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    foreach ($dir in $pathDirs) {
        if ($dir -like "*WindowsApps*") { continue }
        $candExe = Join-CandidateExe $dir "python.exe"
        if (-not [string]::IsNullOrWhiteSpace($candExe)) {
            $candidates.Add($candExe)
        }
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
    Write-SetupLog "Attempting automatic user-scoped CPython 3.12 installation..."

    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($null -ne $winget) {
        Write-SetupLog "Trying winget install Python.Python.3.12 (--source winget --scope user)..."
        try {
            & $winget.Source install -e --id Python.Python.3.12 --source winget --scope user --accept-package-agreements --accept-source-agreements --silent
            if ($LASTEXITCODE -eq 0) {
                Refresh-ProcessPathFromRegistry
                $found = Find-BestPython ""
                if ($null -ne $found) {
                    $fInfo = Test-UsablePython $found
                    if ($null -ne $fInfo -and $fInfo.Major -eq 3 -and $fInfo.Minor -eq 12) {
                        return $found
                    }
                }
            } else {
                Write-SetupLog "winget install exited with code $LASTEXITCODE; falling back to verified CPython 3.12.10 installer."
            }
        } catch {
            Write-SetupLog "winget install error: $($_.Exception.Message); falling back to verified CPython 3.12.10 installer."
        }
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $installerUrls = @(
        "https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-amd64.exe",
        "https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-amd64.exe",
        "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
    )
    $installerPath = [System.IO.Path]::Combine($CleanTemp, "python-3.12.10-amd64.exe")
    $downloadedOk = $false
    foreach ($installerUrl in $installerUrls) {
        try {
            if ([System.IO.File]::Exists($installerPath)) {
                Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
            }
            Write-SetupLog "Downloading CPython 3.12.10 installer from $installerUrl ..."
            Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing -TimeoutSec 90
            if (-not [System.IO.File]::Exists($installerPath)) { continue }
            $fileLen = (Get-Item -LiteralPath $installerPath).Length
            if ($fileLen -lt 15MB) {
                Write-SetupLog "WARN: Downloaded file too small ($fileLen bytes) from $installerUrl; trying next mirror."
                Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
                continue
            }
            $sig = Get-AuthenticodeSignature -FilePath $installerPath
            if ($sig.Status -ne "Valid" -or -not ($sig.SignerCertificate.Subject -like "*Python Software Foundation*")) {
                Write-SetupLog "WARN: Authenticode signature verification failed (status=$($sig.Status)) for $installerUrl; trying next mirror."
                Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
                continue
            }
            Write-SetupLog "Verified Authenticode signature (Python Software Foundation, $fileLen bytes)."
            $downloadedOk = $true
            break
        } catch {
            Write-SetupLog "WARN: Download failed from $installerUrl : $($_.Exception.Message)"
            Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $downloadedOk) {
        throw "Failed to download a verified CPython 3.12.10 installer from all mirrors."
    }

    Write-SetupLog "Running silent user-scoped CPython 3.12.10 installation..."
    $proc = Start-Process -FilePath $installerPath -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_pip=1" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "CPython 3.12.10 installer exited with code $($proc.ExitCode)"
    }

    Refresh-ProcessPathFromRegistry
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
        try {
            & $winget.Source install -e --id Microsoft.EdgeWebView2Runtime --source winget --accept-package-agreements --accept-source-agreements --silent
            if ($LASTEXITCODE -eq 0) {
                Write-SetupLog "Edge WebView2 Runtime installed via winget."
                return
            }
        } catch {
            Write-SetupLog "WARN: winget WebView2 install error: $($_.Exception.Message)"
        }
    }

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $wvUrl = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
        $wvExe = [System.IO.Path]::Combine($CleanTemp, "MicrosoftEdgeWebview2Setup.exe")
        Write-SetupLog "Downloading Edge WebView2 Evergreen Bootstrapper..."
        Invoke-WebRequest -Uri $wvUrl -OutFile $wvExe -UseBasicParsing -TimeoutSec 60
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
$CleanUserProf = Clean-EnvPath $env:USERPROFILE
$CargoBin = if (-not [string]::IsNullOrWhiteSpace($CleanUserProf)) {
    [System.IO.Path]::Combine($CleanUserProf, ".cargo\bin")
} else {
    ""
}
if (-not [string]::IsNullOrWhiteSpace($CargoBin) -and [System.IO.Directory]::Exists($CargoBin)) {
    $pathEntries = ($env:PATH -split ";") | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    if ($pathEntries -notcontains $CargoBin) {
        $env:PATH = "$CargoBin;$env:PATH"
    }
}

Write-SetupLog "RepoRoot   : $RepoRoot"
Write-SetupLog "LogsDir    : $LogsDir"
Write-SetupLog "ConfigsDir : $ConfigsDir"

$BundledPython = Join-Path $RepoRoot "runtime\python\python.exe"
$BasePython = Find-BestPython $PythonExe
if ($null -eq $BasePython) {
    if ($CheckOnly) {
        Write-SetupLog "ERROR: No usable Python 3.11+ interpreter found."
        exit 1
    }
    $BasePython = Install-Python312UserScoped
} elseif ([string]::IsNullOrWhiteSpace((Clean-EnvPath $PythonExe)) -and -not $CheckOnly -and -not $UseSystemPython -and -not [System.IO.File]::Exists($BundledPython)) {
    $baseInfo = Test-UsablePython $BasePython
    if ($null -ne $baseInfo -and -not ($baseInfo.Major -eq 3 -and $baseInfo.Minor -eq 12)) {
        if (-not (Test-HasCompatiblePrebuiltWheel $baseInfo.Major $baseInfo.Minor) -and (Test-HasCompatiblePrebuiltWheel 3 12) -and -not (Test-CargoAvailable)) {
            Write-SetupLog "Discovered Python $($baseInfo.Major).$($baseInfo.Minor) has no matching prebuilt Rust wheel (cp312 bundled) and cargo is unavailable; attempting user-scoped CPython 3.12 installation..."
            try {
                $installed312 = Install-Python312UserScoped
                $instInfo = Test-UsablePython $installed312
                if ($null -ne $instInfo -and $instInfo.Major -eq 3 -and $instInfo.Minor -eq 12) {
                    $BasePython = $installed312
                }
            } catch {
                Write-SetupLog "WARN: Automatic CPython 3.12 install failed ($($_.Exception.Message)); falling back to $BasePython."
            }
        }
    }
}
Write-SetupLog "Discovered Python: $BasePython"

$TargetPython = $BasePython
$LocalVenvDir = Join-Path $RepoRoot ".venv"
$AppDataVenvDir = [System.IO.Path]::Combine($AppDataFallback, ".venv")
$VenvDir = if ([System.IO.File]::Exists((Join-Path $LocalVenvDir "Scripts\python.exe"))) {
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

if (-not $CheckOnly -and -not $UseSystemPython -and -not $BaseAlreadyReady -and -not [System.IO.File]::Exists($BundledPython)) {
    $VenvUsable = ($null -ne (Test-UsablePython $VenvPython))
    if ($VenvUsable) {
        # Ensure existing .venv matches BasePython major.minor (e.g. upgrade old 3.13 .venv to 3.12)
        $bInfo = Test-UsablePython $BasePython
        $vInfo = Test-UsablePython $VenvPython
        if ($null -ne $bInfo -and $null -ne $vInfo -and ($bInfo.Major -ne $vInfo.Major -or $bInfo.Minor -ne $vInfo.Minor)) {
            Write-SetupLog "Existing .venv Python ($($vInfo.Major).$($vInfo.Minor)) differs from target ($($bInfo.Major).$($bInfo.Minor)); recreating .venv..."
            $VenvUsable = $false
        }
    }
    if (-not $VenvUsable) {
        Write-SetupLog "Creating isolated virtual environment at $VenvDir ..."
        $venvArgs = @("-m", "venv")
        if (Test-Path -LiteralPath $VenvDir) {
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
            } elseif (-not [string]::IsNullOrWhiteSpace($CleanUserProf)) {
                $uvLocal = [System.IO.Path]::Combine($CleanUserProf, ".local\bin\uv.exe")
                if ([System.IO.File]::Exists($uvLocal)) {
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
        $BootstrapExit = $LASTEXITCODE
        # Self-heal once if an interrupted previous run left a corrupted .venv
        if ($BootstrapExit -ne 0 -and $TargetPython -eq $VenvPython -and -not $UseSystemPython) {
            Write-SetupLog "WARN: env_bootstrap failed inside existing .venv (exit=$BootstrapExit); recreating .venv and retrying once..."
            try {
                & $BasePython -m venv --clear $VenvDir
                if ($LASTEXITCODE -eq 0 -and $null -ne (Test-UsablePython $VenvPython)) {
                    & $TargetPython @setupArgs
                    $BootstrapExit = $LASTEXITCODE
                }
            } catch {
                Write-SetupLog "WARN: .venv recreation retry failed: $($_.Exception.Message)"
            }
        }
    }
    if ($CheckOnly) {
        $BootstrapExit = $LASTEXITCODE
    }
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
