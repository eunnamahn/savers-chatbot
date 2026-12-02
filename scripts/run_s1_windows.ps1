# SAVERS 챗봇 LLM 프로브 실행 (Windows PowerShell 5.1)
# 사용법: 저장소 폴더에서  powershell -ExecutionPolicy Bypass -File scripts\run_s1_windows.ps1 [-Variant s2-cached] [-Probe service-tune]
#   s1 = 문자 bigram + LLM (기본), s2-cached = BGE-M3+BM25 검색(미리 계산해 커밋한 결과) + LLM
# API 키는 화면에 표시되지 않게 입력받고, 이 창의 환경 변수에만 잠깐 두었다가 지운다. 파일로 저장하지 않는다.
# PowerShell 5.1은 Stop일 때 네이티브 명령의 stderr 출력만으로도 멈춘다. 실패는 $LASTEXITCODE로 직접 확인한다.
param(
    [ValidateSet("s1", "s2-cached")][string]$Variant = "s1",
    # team = 팀 프로브 34건, service-tune = 서비스 프로브 조정용 34건 (시험용은 이 스크립트로 돌리지 않음)
    [ValidateSet("team", "service-tune")][string]$Probe = "team"
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($repo -like "*\System32*") { throw "System32 아래에서는 실행하지 마세요. C:\Users\baduk\ 아래에 clone 하세요." }

# 1) 파이썬 3.12 이상 찾기 (py 런처에 등록된 것 전부, 그다음 PATH의 python)
function Get-PyVersion([string]$exe) {
    try {
        $v = & $exe -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return [version]($v.Trim()) }
    } catch {}
    return $null
}
$candidates = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $candidates += (& py -0p 2>$null) | ForEach-Object { if ($_ -match '([A-Za-z]:\\.+?\.exe)') { $Matches[1] } }
}
$pathPy = Get-Command python -ErrorAction SilentlyContinue
if ($pathPy -and $pathPy.Source -notlike "*WindowsApps*") { $candidates += $pathPy.Source }

$basePy = $null
foreach ($c in $candidates) {
    $ver = Get-PyVersion $c
    if ($ver -and $ver -ge [version]"3.12") { $basePy = $c; Write-Host "파이썬 $ver 사용: $c"; break }
}
if (-not $basePy) {
    Write-Host ""
    Write-Host "파이썬 3.12 이상이 없습니다. 아래 한 줄로 설치한 뒤, PowerShell 창을 새로 열고 이 스크립트를 다시 실행하세요."
    Write-Host "    winget install -e --id Python.Python.3.12"
    Write-Host "찾아본 후보: $($candidates -join ', ')"
    exit 1
}

# 가상 환경 (전에 실패해 반쯤 만들어진 .venv는 지우고 다시 만든다)
$py = Join-Path $repo ".venv\Scripts\python.exe"
if ((Test-Path ".venv") -and -not (Get-PyVersion $py)) { Remove-Item -Recurse -Force ".venv" }
if (-not (Test-Path $py)) {
    Write-Host "가상 환경을 만듭니다 (.venv)"
    & $basePy -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "가상 환경 생성 실패" }
}
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "패키지 설치 실패" }

# 2) LLM 없는 테스트 먼저 (실패하면 비용을 쓰지 않고 멈춘다)
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "테스트 실패. 결과를 Claude에게 보여 주세요." }

# 3) API 키 입력 (화면에 안 보임)
$secure = Read-Host "Anthropic API 키를 붙여 넣고 Enter (화면에 표시되지 않음)" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $env:ANTHROPIC_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    # 4) 실행: 34건, Haiku 5.5, 예상 비용 1~2센트
    if ($Probe -eq "team") { & $py eval\run_probe.py --variant $Variant }
    else { & $py eval\run_probe.py --variant $Variant --probe service --split tune }
    if ($LASTEXITCODE -ne 0) { throw "$Variant 실행 실패" }
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    Remove-Item Env:\ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
}

Write-Host ""
$folder = $Variant.Split("-")[0]
$suffix = if ($Probe -eq "team") { "" } else { "-service-tune" }
Write-Host "완료. 결과 파일: eval\results\$folder\probe-$Variant$suffix.json"
Write-Host "이 파일만 커밋해서 올리거나, 위 요약 출력을 Claude에게 보여 주세요. 키는 어디에도 저장되지 않았습니다."
