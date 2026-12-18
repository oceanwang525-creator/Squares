# Optional CPU-only bridge for machines permitted to run local builds.
# Requires the pinned FamilyForge checkout and GCC/MinGW-w64 (tested with GCC 16.2).
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$SourceRoot,
    [string]$Compiler = 'C:\msys64\ucrt64\bin\g++.exe',
    [switch]$RunCoreTests
)
$ErrorActionPreference = 'Stop'
$Revision = 'a74143ec1a29aaf5ad0c3a04187c1c1ae79bea5b'
$Checkout = (Resolve-Path -LiteralPath $SourceRoot).Path
$NativePath = Join-Path $Checkout 'native'
$Head = & git -C $Checkout rev-parse --verify HEAD
if ($LASTEXITCODE -ne 0 -or $Head -ne $Revision) { throw "Expected FamilyForge $Revision" }
$Modified = & git -C $Checkout status --short --untracked-files=all --ignored -- native
if ($LASTEXITCODE -ne 0 -or $Modified) { throw 'A clean native source tree is required' }
$Cxx = (Get-Command -Name $Compiler -CommandType Application -ErrorAction Stop).Source
$Target = Join-Path $PSScriptRoot 'ff_bridge.exe'
$OldPath = $env:PATH
$OldTemp = $env:TEMP
$OldTmp = $env:TMP
try {
    $env:PATH = (Split-Path -Parent $Cxx) + ';' + $OldPath
    $Flags = @('-O3','-std=c++17','-DNOMINMAX','-static','-I',(Join-Path $NativePath 'include'))
    $Operators = @('sha256','geometry','konig_splice','families_cpu') | ForEach-Object {
        Join-Path $NativePath ('src\' + $_ + '.cpp')
    }
    if ($RunCoreTests) {
        $Work = Join-Path $OldTemp ('ff_test_' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $Work | Out-Null
        $env:TEMP = $Work
        $env:TMP = $Work
        $Tests = Join-Path $Work 'ff_native_core_tests.exe'
        $Extra = @('close_cpu','gzip','json','csv_cert','http_client','v3_client','cuda_stub') | ForEach-Object {
            Join-Path $NativePath ('src\' + $_ + '.cpp')
        }
        # csv_cert.cpp uses std::strchr but omits the <cstring> include on GCC.
        & $Cxx @Flags -include cstring @Operators @Extra (Join-Path $NativePath 'tests\test_native_core.cpp') -lwinhttp -lws2_32 -o $Tests
        if ($LASTEXITCODE -ne 0) { throw 'FamilyForge core tests failed to compile' }
        & $Tests
        if ($LASTEXITCODE -ne 0) { throw 'FamilyForge core tests failed' }
        Write-Output "Core tests and generated fixtures at $Work"
    }
    # Leave out the coordinator, HTTP, native certifier, closer and GPU code.
    & $Cxx @Flags @Operators (Join-Path $PSScriptRoot 'ff_bridge.cpp') -o $Target
    if ($LASTEXITCODE -ne 0) { throw 'Bridge failed to compile' }
    Get-FileHash -LiteralPath $Target -Algorithm SHA256
}
finally {
    $env:PATH = $OldPath
    $env:TEMP = $OldTemp
    $env:TMP = $OldTmp
}
