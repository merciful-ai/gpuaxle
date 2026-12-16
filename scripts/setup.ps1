$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Checked([scriptblock] $Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Command" }
}
Checked { py -3.11 -m venv .venv }
Checked { .\.venv\Scripts\python.exe -m pip install --upgrade pip }
Checked { .\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu }
Checked { npm.cmd ci }
Checked { npm.cmd run build }
Write-Host 'Ready. Download a demo with .\.venv\Scripts\python.exe scripts\download_demo.py'
Write-Host 'Launch with .\.venv\Scripts\python.exe -m gpuaxle.desktop'
