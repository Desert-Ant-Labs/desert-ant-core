param(
    [ValidateSet("windows-x64", "windows-arm64")]
    [string]$Target = ""
)

$ErrorActionPreference = "Stop"

if (-not $Target) {
    if ($env:DAL_WINDOWS_ARM64 -or $env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
        $Target = "windows-arm64"
    } else {
        $Target = "windows-x64"
    }
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LockPath = Join-Path $Root "kernels.lock.json"
if (-not (Test-Path $LockPath)) { throw "Missing $LockPath" }

$Name = "antkernels-$Target.zip"
$Lock = Get-Content -Raw $LockPath | ConvertFrom-Json
$Entry = $Lock.artifacts.$Name
if (-not $Entry) { throw "$Name not found in $LockPath" }

$Url = $Entry.url
$ExpectedSha = $Entry.sha256.ToLowerInvariant()
$Dest = Join-Path $Root "Vendor\antkernels\$Target"
$Stamp = Join-Path $Dest ".sha256"

if ((Test-Path $Stamp) -and ((Get-Content -Raw $Stamp).Trim().ToLowerInvariant() -eq $ExpectedSha) -and (Test-Path (Join-Path $Dest "lib\antkernels.lib"))) {
    Write-Host "Vendor/antkernels/$Target is current ($ExpectedSha)"
    exit 0
}

Write-Host "Vendoring $Name from $Url..."
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("dal-antkernels-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
try {
    $Archive = Join-Path $TmpDir $Name
    Invoke-WebRequest -Uri $Url -OutFile $Archive
    $ActualSha = (Get-FileHash -Path $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "SHA-256 mismatch for $Name (got $ActualSha, expected $ExpectedSha)"
    }
    if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
    New-Item -ItemType Directory -Force -Path $Dest | Out-Null
    Expand-Archive -Path $Archive -DestinationPath $Dest -Force
    Set-Content -Path $Stamp -Value $ExpectedSha -NoNewline
    Write-Host "Vendored $Name into $Dest"
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
