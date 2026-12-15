<#
.SYNOPSIS
    Build the standalone Windows x64 installer executable for AutoGakumas.
.DESCRIPTION
    PowerShell 5.1 compatible end-to-end installer build pipeline:
    1. Runs scripts\build_windows_portable.ps1 -BundlePortable to build the Rust
       wheel (unless -SkipWheel), AutoGakumas.exe, and clean staged tree
       dist\AutoGakumas-win64\ (excluding demo/state, demo/tests, demo/cache, logs, csv).
    2. Compiles desktop_app release binaries (AutoGakumas, AutoGakumasSetup, pack_installer)
       with embedded multi-DPI .ico, VS_VERSION_INFO, and asInvoker Win32 manifest.
    3. Packs dist\AutoGakumas-win64\ onto AutoGakumasSetup.exe via pack_installer.exe
       to produce dist\AutoGakumas-Setup-0.2.0-preview.1-x64.exe with CRC32 integrity verification.
    4. Prints final size + SHA-256 checksum and asserts demo/state does not exist.
#>
param(
    [switch]$SkipWheel,
    [string]$PythonExe = "",
    [string]$OutputName = "AutoGakumas-Setup-0.2.0-preview.1-x64.exe"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# Prepend Cargo bin directory to PATH
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $CargoBin) {
    $pathEntries = ($env:PATH -split ";") | Where-Object { $_ -ne "" }
    if ($pathEntries -notcontains $CargoBin) {
        $env:PATH = "$CargoBin;$env:PATH"
    }
}

Write-Host "[AutoGakumas Installer] Step 1/3: Building portable staging tree..."
$PortableScript = Join-Path $PSScriptRoot "build_windows_portable.ps1"
$portableParams = @{
    BundlePortable = $true
}
if ($SkipWheel) {
    $portableParams["SkipWheel"] = $true
}
if (-not [string]::IsNullOrWhiteSpace($PythonExe)) {
    $portableParams["PythonExe"] = $PythonExe
}
& $PortableScript @portableParams
if ($LASTEXITCODE -ne 0) {
    throw "build_windows_portable.ps1 failed with exit code $LASTEXITCODE"
}

Write-Host "[AutoGakumas Installer] Step 2/3: Building native Win32 Setup & Packer binaries..."
$DesktopManifest = Join-Path $RepoRoot "desktop_app\Cargo.toml"
& cargo build --release --bins --manifest-path $DesktopManifest
if ($LASTEXITCODE -ne 0) {
    throw "cargo build --release --bins failed with exit code $LASTEXITCODE"
}

$ReleaseDir = Join-Path $RepoRoot "desktop_app\target\release"
$DesktopExe = Join-Path $ReleaseDir "AutoGakumas.exe"
$SetupStubExe = Join-Path $ReleaseDir "AutoGakumasSetup.exe"
$PackerExe = Join-Path $ReleaseDir "pack_installer.exe"
$StageRoot = Join-Path $RepoRoot "dist\AutoGakumas-win64"

foreach ($req in @($DesktopExe, $SetupStubExe, $PackerExe)) {
    if (-not (Test-Path $req)) {
        throw "Required built binary missing: $req"
    }
}

# Sync latest icon-embedded AutoGakumas.exe to root and staging dir
Copy-Item -Path $DesktopExe -Destination (Join-Path $RepoRoot "AutoGakumas.exe") -Force
Copy-Item -Path $DesktopExe -Destination (Join-Path $StageRoot "AutoGakumas.exe") -Force

$OutputExe = Join-Path (Join-Path $RepoRoot "dist") $OutputName
Write-Host "[AutoGakumas Installer] Step 3/3: Packing installer -> $OutputExe"
$packOut = & $PackerExe --stub $SetupStubExe --source $StageRoot --output $OutputExe
if ($LASTEXITCODE -ne 0) {
    throw "pack_installer.exe failed with exit code $LASTEXITCODE"
}
Write-Host $packOut

if (-not (Test-Path $OutputExe)) {
    throw "Expected installer output not found: $OutputExe"
}

$Info = Get-Item $OutputExe
$Hash = (Get-FileHash -Path $OutputExe -Algorithm SHA256).Hash
$SizeMB = [math]::Round($Info.Length / 1MB, 2)
Write-Host "[AutoGakumas Installer] Ready!"
Write-Host "  Path   : $($Info.FullName)"
Write-Host "  Size   : $SizeMB MB ($($Info.Length) bytes)"
Write-Host "  SHA256 : $Hash"

if (Test-Path (Join-Path $RepoRoot "demo\state")) {
    throw "Invariant violated: demo/state exists!"
}

exit 0
