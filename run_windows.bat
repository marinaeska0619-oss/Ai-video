@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY_CMD="

py -3 --version >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_CMD=py -3"
    goto :found_python
)

python --version >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_CMD=python"
    goto :found_python
)

for /d %%D in ("%LocalAppData%\Programs\Python\Python31*") do (
    if exist "%%~fD\python.exe" (
        set "PY_CMD="%%~fD\python.exe""
        goto :found_python
    )
)

echo [ОШИБКА] Не найден Python 3.10+. Установите с https://www.python.org/downloads/
echo или выполните: winget install -e --id Python.Python.3.11
pause
exit /b 1

:found_python
if not exist ".venv\Scripts\python.exe" (
    echo [Первый запуск] Создание виртуального окружения .venv и установка пакетов...
    !PY_CMD! -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt certifi
    if !errorlevel! neq 0 (
        echo [ОШИБКА] Не удалось установить зависимости.
        pause
        exit /b 1
    )
)

where ffmpeg >nul 2>&1
if !errorlevel! neq 0 (
    if not exist "bin\ffmpeg.exe" (
        echo [Первый запуск] Автоматическая загрузка портативного FFmpeg в папку bin\...
        ".venv\Scripts\python.exe" build_exe.py --prepare-only
    )
)

if "%~1"=="" (
    ".venv\Scripts\python.exe" montage.py --menu
    echo.
    pause
) else (
    ".venv\Scripts\python.exe" montage.py %*
)
