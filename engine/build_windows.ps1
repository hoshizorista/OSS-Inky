param(
    [string]$Arch = "sm_75"
)
$ErrorActionPreference = "Stop"

$EngineDir = $PSScriptRoot
$SrcCu = Join-Path $EngineDir "ossinky_engine.cu"
$OutDll = Join-Path $EngineDir "ossinky_engine.dll"
$PtxReport = Join-Path $EngineDir "ptxas_engine_report.txt"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = $null
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsPath) {
        $cand = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $cand) { $vcvars = $cand }
    }
}
if (-not $vcvars) {
    $fallbacks = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($f in $fallbacks) { if (Test-Path $f) { $vcvars = $f; break } }
}
if (-not $vcvars) {
    throw "Could not find Visual Studio vcvars64.bat. Install Visual Studio C++ Build Tools."
}

$nvcc = (Get-Command nvcc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
if (-not $nvcc) {
    $cudaDirs = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    foreach ($d in $cudaDirs) {
        $cand = Join-Path $d.FullName "bin\nvcc.exe"
        if (Test-Path $cand) { $nvcc = $cand; break }
    }
}
if (-not $nvcc) {
    throw "Could not find nvcc.exe. Install NVIDIA CUDA Toolkit 12.x."
}

Write-Host "Building OSS-Inky CUDA engine ($Arch)..."
Write-Host "  vcvars : $vcvars"
Write-Host "  nvcc   : $nvcc"

$cmd = "call `"$vcvars`" >nul && `"$nvcc`" -O3 -arch=$Arch --use_fast_math -std=c++17 --shared -Xcompiler `"/MD /O2 /arch:AVX2 /EHsc /openmp`" -Xptxas -v -I`"$EngineDir`" -o `"$OutDll`" `"$SrcCu`" -lcublas 2>&1"
$output = cmd /c $cmd
$exitCode = $LASTEXITCODE
$output | Out-File -FilePath $PtxReport -Encoding utf8
$output | Write-Host

if ($exitCode -ne 0) {
    throw "NVCC build failed with exit code $exitCode"
}

$spills = Select-String -Path $PtxReport -Pattern "spill stores|spill loads" | Where-Object { $_.Line -notmatch "0 bytes spill stores, 0 bytes spill loads" }
if ($spills) {
    Write-Warning "Register spills detected in PTXAS report! Check $PtxReport"
} else {
    Write-Host "PTXAS verified: 0 register spills across all kernels!"
}
Write-Host "Built: $OutDll"
