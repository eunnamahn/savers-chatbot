# SAVERS 챗봇 S1 프로브 실행 (Windows PowerShell 5.1)
# 사용법: 저장소 폴더에서  powershell -ExecutionPolicy Bypass -File scripts\run_s1_windows.ps1
# API 키는 화면에 표시되지 않게 입력받고, 이 창의 환경 변수에만 잠깐 두었다가 지운다. 파일로 저장하지 않는다.
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($repo -like "*\System32*") { throw "System32 아래에서는 실행하지 마세요. C:\Users\baduk\ 아래에 clone 하세요." }

# 1) 가상 환경과 패키지
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "가상 환경을 만듭니다 (.venv)"
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { python -m venv .venv }
}
$py = Join-Path $repo ".venv\Scripts\python.exe"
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
    # 4) S1 실행: 34건, Haiku 5.5, 예상 비용 1센트 미만
    & $py eval\run_probe.py --variant s1
    if ($LASTEXITCODE -ne 0) { throw "S1 실행 실패" }
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    Remove-Item Env:\ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "완료. 결과 파일: eval\results\s1\probe-s1.json"
Write-Host "이 파일만 커밋해서 올리거나, 위 요약 출력을 Claude에게 보여 주세요. 키는 어디에도 저장되지 않았습니다."
