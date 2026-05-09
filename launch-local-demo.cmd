@echo off
setlocal
cd /d "%~dp0"

set "PORT=8080"
set "PYTHON_CMD="

if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_CMD=""%~dp0.venv\Scripts\python.exe"""
if not defined PYTHON_CMD if exist "%~dp0venv\Scripts\python.exe" set "PYTHON_CMD=""%~dp0venv\Scripts\python.exe"""
if not defined PYTHON_CMD (
  where py >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
  where python >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
  echo 未找到可用的 Python 解释器。
  echo 请先安装 Python，或使用 VS Code Live Server 打开 index.html。
  pause
  exit /b 1
)

echo 正在启动 Light-ResKAN 本地演示服务: http://127.0.0.1:%PORT%/
start "" http://127.0.0.1:%PORT%/
call %PYTHON_CMD% -m http.server %PORT%