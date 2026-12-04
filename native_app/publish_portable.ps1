# VoiceWriter Native (Windows x64) 포터블 배포 빌드 스크립트 (모델 미포함!)
param(
    [switch]$SelfContained = $false
)

$ErrorActionPreference = "Stop"
$dotnetRoot = "$env:LOCALAPPDATA\Microsoft\dotnet"
if (Test-Path "$dotnetRoot\dotnet.exe") {
    $env:DOTNET_ROOT = $dotnetRoot
    $env:PATH = "$dotnetRoot;$env:PATH"
}

$proj = Join-Path $PSScriptRoot "VoiceWriterNative.csproj"
$outDir = Join-Path $PSScriptRoot "publish\VoiceWriter"
if (Test-Path $outDir) { Remove-Item -Recurse -Force $outDir }

$scArg = if ($SelfContained) { "true" } else { "false" }
dotnet publish $proj -c Release -r win-x64 --self-contained $scArg -o $outDir

# 모델 및 사용자 데이터 제외 확인
$dataDir = Join-Path $outDir "data"
if (Test-Path $dataDir) { Remove-Item -Recurse -Force $dataDir }

# Windows x64 외 불필요한 타 플랫폼(Linux/macOS/ARM64/x86) 네이티브 바이너리 제거
$runtimesDir = Join-Path $outDir "runtimes"
if (Test-Path $runtimesDir) {
    Get-ChildItem -Directory -Recurse $runtimesDir | Where-Object {
        $_.Name -match '^(linux|osx|macos|win-x86|win-arm64|android|ios)'
    } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

$totalBytes = (Get-ChildItem -Recurse -File $outDir | Measure-Object -Property Length -Sum).Sum
$totalMB = [math]::Round($totalBytes / 1MB, 2)
Write-Host "빌드 완료: $outDir"
Write-Host "배포 폴더 총 크기 (모델 제외): $totalMB MB"

$zipPath = Join-Path $PSScriptRoot "publish\VoiceWriter-native-win64.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path $outDir -DestinationPath $zipPath -CompressionLevel Optimal
$zipMB = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "ZIP 크기: $zipMB MB ($zipPath)"
