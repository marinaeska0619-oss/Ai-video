@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ====================================================================
echo   AI Montage - Автоматическая сборка автономного .EXE для Windows
echo ====================================================================
echo.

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

echo [ОШИБКА] На компьютере не найден установленный Python 3.10+.
echo Установите Python 3.11 с https://www.python.org/downloads/
echo ^(при установке обязательно отметьте галочку "Add python.exe to PATH"^)
echo или выполните в терминале:
echo     winget install -e --id Python.Python.3.11
echo.
pause
exit /b 1

:found_python
echo [1/3] Найден интерпретатор Python: !PY_CMD!

if not exist ".venv_build\Scripts\python.exe" (
    echo [2/3] Создание изолированного окружения сборки .venv_build...
    !PY_CMD! -m venv .venv_build
    if !errorlevel! neq 0 (
        echo [ОШИБКА] Не удалось создать виртуальное окружение .venv_build.
        pause
        exit /b 1
    )
    ".venv_build\Scripts\python.exe" -m pip install --upgrade pip >nul
)

".venv_build\Scripts\python.exe" -c "import faster_whisper, edge_tts, cv2, numpy, PIL, certifi, PyInstaller" >nul 2>&1
if !errorlevel! neq 0 (
    echo [2/3] Установка пакетов ^(faster-whisper, edge-tts, opencv, pyinstaller^)...
    ".venv_build\Scripts\python.exe" -m pip install -r requirements.txt "pyinstaller>=6.0" certifi
    if !errorlevel! neq 0 (
        echo [ОШИБКА] Ошибка установки зависимостей через pip. Проверьте интернет.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Все необходимые библиотеки уже установлены.
)

echo [3/3] Запуск сборки montage.exe...
".venv_build\Scripts\python.exe" build_exe.py --skip-pip %*
set "EXIT_CODE=!errorlevel!"

echo.
if !EXIT_CODE! equ 0 (
    echo Готово! Папка с программой: "%~dp0dist\montage"
) else (
    echo [ОШИБКА] Сборка завершилась с кодом !EXIT_CODE!.
)
echo.
pause
exit /b !EXIT_CODE!
