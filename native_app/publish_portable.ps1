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
# 실행 중인 포터블 폴더에는 사용자 녹음과 모델이 있을 수 있으므로 재사용하지 않는다.
$publishRoot = Join-Path $PSScriptRoot "publish"
if ((Test-Path (Join-Path $publishRoot "VoiceWriter")) -or
    (Test-Path (Join-Path $publishRoot "VoiceWriter-native-win64.zip"))) {
    $publishRoot = Join-Path $publishRoot (Get-Date -Format "yyyyMMdd-HHmmss-fff")
}
$outDir = Join-Path $publishRoot "VoiceWriter"
New-Item -ItemType Directory -Path $outDir -ErrorAction Stop | Out-Null

$scArg = if ($SelfContained) { "true" } else { "false" }
dotnet publish $proj -c Release -r win-x64 --self-contained $scArg -o $outDir
if ($LASTEXITCODE -ne 0) { throw "dotnet publish 실패 ($LASTEXITCODE)" }

# 모델 및 사용자 데이터 제외 확인
$dataDir = Join-Path $outDir "data"
if (Test-Path $dataDir) { throw "배포 폴더에 사용자 데이터가 있어 압축을 중단합니다." }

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

$zipPath = Join-Path $publishRoot "VoiceWriter-native-win64.zip"
Compress-Archive -Path $outDir -DestinationPath $zipPath -CompressionLevel Optimal
$zipMB = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "ZIP 크기: $zipMB MB ($zipPath)"
