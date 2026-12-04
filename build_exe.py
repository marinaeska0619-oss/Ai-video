#!/usr/bin/env python3
"""
Автобилдер автономного исполняемого файла (.exe для Windows / бинарника для Linux и macOS)
для видеоредактора «AI Montage» на базе PyInstaller.

Что делает скрипт автоматически:
1. Проверяет Python 3.10+ и при необходимости доустанавливает зависимости + PyInstaller.
2. Находит или автоматически скачивает портативные ffmpeg + ffprobe (в папку bin/).
3. Подготавливает кириллический шрифт DejaVuSans-Bold.ttf (в папку fonts/).
4. Собирает автономный montage.exe со всеми моделями VAD, каскадами лиц OpenCV, SSL-сертификатами и FFmpeg.
5. Проверяет работоспособность собранного .exe и упаковывает готовую сборку в ZIP-архив.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
BIN_DIR = PROJECT_ROOT / "bin"
FONTS_DIR = PROJECT_ROOT / "fonts"
DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"

WIN64_FFMPEG_PRIMARY_URL = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
)
GYAN_LATEST_API_URL = "https://api.github.com/repos/GyanD/codexffmpeg/releases/latest"
DEJAVU_FONT_ZIP_URL = (
    "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.zip"
)

METADATA_PACKAGES = (
    "faster-whisper",
    "ctranslate2",
    "huggingface-hub",
    "tokenizers",
    "onnxruntime",
    "tqdm",
    "packaging",
    "requests",
    "filelock",
    "fsspec",
    "edge-tts",
    "aiohttp",
    "certifi",
    "numpy",
    "Pillow",
)

EXCLUDED_MODULES = (
    "tkinter",
    "matplotlib",
    "scipy",
    "torch",
    "torchaudio",
    "torchvision",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "IPython",
    "notebook",
    "pytest",
)


def _setup_utf8_console() -> None:
    """Включает UTF-8 в консоли Windows для корректного отображения русского текста."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def info(msg: str) -> None:
    print(f"[Автобилдер] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[ВНИМАНИЕ] {msg}", file=sys.stderr, flush=True)


def fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[ОШИБКА СБОРКИ] {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _download_with_progress(url: str, dest: Path, label: str) -> None:
    """Скачивает файл по HTTPS с отображением прогресса в мегабайтах."""
    info(f"Скачивание {label}: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "AI-Montage-AutoBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -10
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 10 or downloaded == total:
                    last_pct = pct
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    print(f"  ... {pct:3d}% ({mb_done:.1f} / {mb_tot:.1f} МБ)", flush=True)
            elif downloaded % (5 * 1024 * 1024) < 256 * 1024:
                print(f"  ... скачано {downloaded / (1024 * 1024):.1f} МБ", flush=True)


def ensure_build_dependencies(skip_pip: bool = False) -> None:
    """Проверяет и при необходимости устанавливает зависимости проекта и PyInstaller."""
    required_specs = ("faster_whisper", "edge_tts", "cv2", "numpy", "PIL", "certifi", "PyInstaller")
    missing = [mod for mod in required_specs if importlib.util.find_spec(mod) is None]
    if not missing:
        info("Все Python-зависимости и PyInstaller уже установлены.")
        return

    if skip_pip:
        fail(f"Отсутствуют пакеты: {', '.join(missing)}. Запустите сборку без --skip-pip.")

    info(f"Установка недостающих пакетов ({', '.join(missing)})...")
    req_file = PROJECT_ROOT / "requirements.txt"
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "-r",
        str(req_file),
        "pyinstaller>=6.0",
        "certifi",
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        fail("Не удалось установить зависимости через pip. Проверьте подключение к интернету.")


def _resolve_gyan_win64_url() -> Optional[str]:
    """Резервный поиск ссылки на сборку FFmpeg для Windows через GitHub API (GyanD/codexffmpeg)."""
    try:
        req = urllib.request.Request(GYAN_LATEST_API_URL, headers={"User-Agent": "AI-Montage-AutoBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        for asset in data.get("assets", []):
            name = asset.get("name", "")
            if name.endswith("essentials_build.zip"):
                return asset.get("browser_download_url")
    except Exception:
        return None
    return None


def ensure_local_ffmpeg(allow_download: bool = True) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Находит или скачивает ffmpeg и ffprobe в локальную папку bin/,
    чтобы собранный .exe работал на любом ПК без ручной установки FFmpeg.
    """
    ext = ".exe" if os.name == "nt" else ""
    local_ffmpeg = BIN_DIR / f"ffmpeg{ext}"
    local_ffprobe = BIN_DIR / f"ffprobe{ext}"

    if local_ffmpeg.is_file() and local_ffprobe.is_file():
        info(f"Найдены локальные бинарники FFmpeg в {BIN_DIR}")
        return local_ffmpeg, local_ffprobe

    sys_ffmpeg = shutil.which("ffmpeg")
    sys_ffprobe = shutil.which("ffprobe")
    if sys_ffmpeg and sys_ffprobe:
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sys_ffmpeg, local_ffmpeg)
        shutil.copy2(sys_ffprobe, local_ffprobe)
        if os.name != "nt":
            local_ffmpeg.chmod(local_ffmpeg.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            local_ffprobe.chmod(local_ffprobe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        info(f"Системные ffmpeg и ffprobe скопированы в {BIN_DIR}")
        return local_ffmpeg, local_ffprobe

    if not allow_download:
        warn("FFmpeg не найден и автозагрузка отключена (--no-ffmpeg). Потребуется системный FFmpeg в PATH.")
        return None, None

    if os.name != "nt":
        warn("Автозагрузка FFmpeg поддерживается для Windows x64. Установите пакет ffmpeg через пакетный менеджер ОС.")
        return None, None

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    urls = [WIN64_FFMPEG_PRIMARY_URL]
    fallback_url = _resolve_gyan_win64_url()
    if fallback_url:
        urls.append(fallback_url)

    with tempfile.TemporaryDirectory(prefix="aimontage_ffmpeg_") as tmp:
        zip_path = Path(tmp) / "ffmpeg_win64.zip"
        downloaded = False
        for url in urls:
            try:
                _download_with_progress(url, zip_path, "портативного FFmpeg для Windows x64")
                downloaded = True
                break
            except Exception as exc:
                warn(f"Не удалось скачать с {url}: {exc}")

        if not downloaded:
            warn("Не удалось автоматически скачать FFmpeg. Установите его вручную: winget install Gyan.FFmpeg")
            return None, None

        info("Распаковка ffmpeg.exe и ffprobe.exe...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                base_name = Path(member).name.lower()
                if base_name == "ffmpeg.exe":
                    with zf.open(member) as src, open(local_ffmpeg, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                elif base_name == "ffprobe.exe":
                    with zf.open(member) as src, open(local_ffprobe, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    if local_ffmpeg.is_file() and local_ffprobe.is_file():
        info(f"Портативные ffmpeg.exe и ffprobe.exe готовы: {BIN_DIR}")
        return local_ffmpeg, local_ffprobe

    warn("Архив FFmpeg распакован, но ffmpeg.exe/ffprobe.exe не обнаружены.")
    return None, None


def ensure_local_font() -> Optional[Path]:
    """Подготавливает шрифт DejaVuSans-Bold.ttf в папке fonts/ для гарантированной поддержки кириллицы."""
    target = FONTS_DIR / "DejaVuSans-Bold.ttf"
    if target.is_file():
        return target

    win_dir = Path(os.environ.get("WINDIR", "C:/Windows"))
    system_candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
        Path("/usr/local/share/fonts/DejaVuSans-Bold.ttf"),
        Path("/Library/Fonts/DejaVuSans-Bold.ttf"),
        win_dir / "Fonts" / "DejaVuSans-Bold.ttf",
    ]
    for cand in system_candidates:
        if cand.is_file():
            FONTS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, target)
            info(f"Шрифт DejaVuSans-Bold.ttf скопирован в {target}")
            return target

    try:
        FONTS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="aimontage_font_") as tmp:
            zip_path = Path(tmp) / "dejavu.zip"
            _download_with_progress(DEJAVU_FONT_ZIP_URL, zip_path, "шрифта DejaVuSans-Bold.ttf")
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if Path(member).name == "DejaVuSans-Bold.ttf":
                        with zf.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        info(f"Шрифт DejaVuSans-Bold.ttf установлен в {target}")
                        return target
    except Exception as exc:
        warn(f"Не удалось скачать DejaVuSans-Bold.ttf ({exc}) — будет использован системный Arial Bold.")

    return target if target.is_file() else None


def _find_haar_cascade() -> Optional[Path]:
    """Находит XML-файл каскада Хаара из установленного пакета OpenCV."""
    try:
        import cv2

        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            p = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if p.is_file():
                return p
    except Exception:
        pass
    return None


def _installed_metadata_flags() -> List[str]:
    """Формирует список флагов --copy-metadata только для реально установленных в окружении пакетов."""
    flags: List[str] = []
    for dist_name in METADATA_PACKAGES:
        try:
            importlib_metadata.version(dist_name)
            flags.extend(["--copy-metadata", dist_name])
        except importlib_metadata.PackageNotFoundError:
            pass
    return flags


def _write_helper_files(bundle_dir: Path, exe_name: str) -> None:
    """Создаёт удобный .bat для запуска меню и памятку с примерами команд рядом с montage.exe."""
    if os.name == "nt":
        bat_content = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            'cd /d "%~dp0"\r\n'
            f'"{exe_name}" --menu\r\n'
            "if errorlevel 1 pause\r\n"
        )
        (bundle_dir / "Запустить_AI_Montage.bat").write_text(bat_content, encoding="utf-8")

    cheatsheet = (
        "AI Montage — Быстрая памятка по запуску\n"
        "=======================================\n\n"
        "1. Интерактивное пошаговое меню:\n"
        f"   {exe_name} --menu\n"
        "   (или просто дважды кликните по montage.exe / Запустить_AI_Montage.bat)\n\n"
        "2. Автосклейка папки с видео и фото под биты музыки:\n"
        f'   {exe_name} assemble "./clips" -o promo.mp4 --music track.mp3 --beat-sync --smart --title "Лето"\n\n'
        "3. Нарезка лучших вертикальных клипов Shorts/Reels из длинного видео:\n"
        f"   {exe_name} highlights stream.mp4 -o shorts_out --count 3 --vertical --captions --reel\n\n"
        "4. Чистка пауз, удаление слов-паразитов («эээ», «хм») и вшивание субтитров:\n"
        f"   {exe_name} clean talking_head.mp4 -o clean.mp4 --remove-fillers\n\n"
        "5. Генерация озвученного ролика по теме:\n"
        f'   {exe_name} generate --topic "5 фактов о космосе" --scenes 5 -o space.mp4\n'
    )
    (bundle_dir / "ПРИМЕРЫ_КОМАНД.txt").write_text(cheatsheet, encoding="utf-8")


def _pack_portable_zip(source_dir: Path, zip_path: Path) -> Path:
    """Упаковывает собранную папку приложения в портативный ZIP-архив."""
    info(f"Упаковка портативного архива: {zip_path.name} ...")
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(source_dir.rglob("*")):
            if item.is_file():
                rel = item.relative_to(source_dir.parent)
                zf.write(item, arcname=f"AI-Montage/{item.relative_to(source_dir).as_posix()}")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    info(f"Портативный архив готов: {zip_path} ({size_mb:.1f} МБ)")
    return zip_path


def build_executable(
    onefile: bool = False,
    include_ffmpeg: bool = True,
    make_zip: bool = True,
    clean: bool = False,
) -> Path:
    """Запускает сборку автономного исполняемого файла через PyInstaller."""
    if clean:
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
        shutil.rmtree(DIST_DIR, ignore_errors=True)

    ffmpeg_path, ffprobe_path = ensure_local_ffmpeg(allow_download=include_ffmpeg)
    font_path = ensure_local_font()
    haar_path = _find_haar_cascade()

    sep = os.pathsep
    exe_ext = ".exe" if os.name == "nt" else ""
    exe_filename = f"montage{exe_ext}"

    pyi_cmd: List[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--console",
        "--name",
        "montage",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--specpath",
        str(BUILD_DIR),
        "--onefile" if onefile else "--onedir",
        "--hidden-import",
        "faster_whisper",
        "--hidden-import",
        "ctranslate2",
        "--hidden-import",
        "tokenizers",
        "--hidden-import",
        "huggingface_hub",
        "--collect-data",
        "faster_whisper",
        "--collect-binaries",
        "ctranslate2",
        "--collect-data",
        "ctranslate2",
        "--collect-binaries",
        "tokenizers",
        "--collect-submodules",
        "edge_tts",
    ]

    if importlib.util.find_spec("onnxruntime") is not None:
        pyi_cmd.extend(["--hidden-import", "onnxruntime", "--collect-binaries", "onnxruntime"])
    if importlib.util.find_spec("certifi") is not None:
        pyi_cmd.extend(["--hidden-import", "certifi", "--collect-data", "certifi"])

    pyi_cmd.extend(_installed_metadata_flags())

    if haar_path is not None:
        pyi_cmd.extend(["--add-data", f"{haar_path}{sep}cv2/data"])
    if font_path is not None and font_path.is_file():
        pyi_cmd.extend(["--add-data", f"{font_path}{sep}fonts"])
    if ffmpeg_path is not None and ffmpeg_path.is_file():
        pyi_cmd.extend(["--add-binary", f"{ffmpeg_path}{sep}bin"])
    if ffprobe_path is not None and ffprobe_path.is_file():
        pyi_cmd.extend(["--add-binary", f"{ffprobe_path}{sep}bin"])

    for mod in EXCLUDED_MODULES:
        pyi_cmd.extend(["--exclude-module", mod])

    pyi_cmd.append(str(PROJECT_ROOT / "montage.py"))

    mode_str = "один файл (--onefile)" if onefile else "папка быстрого запуска (--onedir)"
    info(f"Запуск компиляции PyInstaller в режиме: {mode_str}...")
    proc = subprocess.run(pyi_cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        fail(f"PyInstaller завершился с кодом ошибки {proc.returncode}.")

    exe_path = (DIST_DIR / exe_filename) if onefile else (DIST_DIR / "montage" / exe_filename)
    if not exe_path.is_file():
        fail(f"Ожидаемый исполняемый файл не найден: {exe_path}")

    # Контрольный запуск собранного .exe с флагом --help
    info(f"Проверка собранного исполняемого файла: {exe_path.name} --help")
    smoke = subprocess.run([str(exe_path), "--help"], capture_output=True, text=True, errors="replace", check=False)
    if smoke.returncode != 0:
        fail(f"Собранный файл не прошёл самопроверку:\n{smoke.stderr}")

    if not onefile:
        _write_helper_files(exe_path.parent, exe_filename)
        if make_zip:
            plat = f"{platform.system().lower()}-{platform.machine().lower()}"
            zip_out = DIST_DIR / f"AI-Montage-{plat}.zip"
            _pack_portable_zip(exe_path.parent, zip_out)

    print("\n" + "=" * 68)
    print("  СБОРКА УСПЕШНО ЗАВЕРШЕНА!")
    print("=" * 68)
    print(f"  Исполняемый файл: {exe_path}")
    if not onefile:
        print(f"  Папка программы:  {exe_path.parent}")
        print(f"  Быстрый старт:    дважды кликните по {exe_path.name} или Запустить_AI_Montage.bat")
    print("=" * 68)
    return exe_path


def main() -> int:
    _setup_utf8_console()
    if sys.version_info < (3, 10):
        fail(f"Требуется Python 3.10 или новее (текущая версия: {sys.version.split()[0]}).")

    parser = argparse.ArgumentParser(description="Автобилдер автономного .exe для AI Montage.")
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Упаковать всё в один монолитный файл dist/montage.exe (по умолчанию: быстрая папка dist/montage/)",
    )
    parser.add_argument(
        "--no-ffmpeg",
        action="store_true",
        help="Не скачивать и не вшивать портативный FFmpeg внутрь сборки",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Не создавать итоговый портативный ZIP-архив из папки dist/montage",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Только подготовить портативные bin/ffmpeg + fonts/DejaVuSans-Bold.ttf без сборки .exe",
    )
    parser.add_argument(
        "--skip-pip",
        action="store_true",
        help="Пропустить проверку и установку пакетов через pip",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Очистить папки build/ и dist/ перед началом сборки",
    )
    args = parser.parse_args()

    if args.prepare_only:
        ensure_local_ffmpeg(allow_download=not args.no_ffmpeg)
        ensure_local_font()
        info("Подготовка внешних инструментов (FFmpeg и шрифтов) завершена.")
        return 0

    ensure_build_dependencies(skip_pip=args.skip_pip)
    build_executable(
        onefile=args.onefile,
        include_ffmpeg=not args.no_ffmpeg,
        make_zip=not args.no_zip,
        clean=args.clean,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
