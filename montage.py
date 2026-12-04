#!/usr/bin/env python3
"""CLI-интерфейс приложения «AI Montage» (режимы: assemble | highlights | clean | generate + интерактивное меню)."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from aimontage.assemble import run_assemble
from aimontage.clean import run_clean
from aimontage.generate import run_generate
from aimontage.highlights import run_highlights
from aimontage.utils import MontageError, ensure_ffmpeg, log_error, log_info

TRANSITION_CHOICES = ("fade", "dissolve", "slideleft", "circleopen", "zoomin", "random", "none")
ASPECT_CHOICES = ("16:9", "9:16", "1:1", "4:5")


def _configure_runtime_env() -> None:
    """Настраивает UTF-8 вывод в консоли Windows и SSL-сертификаты для скомпилированного .exe."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass

    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    # В замороженном PyInstaller .exe указываем путь к корневым сертификатам certifi для HTTPS/WSS
    if getattr(sys, "frozen", False) and not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            ca_path = certifi.where()
            if ca_path and os.path.isfile(ca_path):
                os.environ.setdefault("SSL_CERT_FILE", ca_path)
                os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_path)
        except Exception:
            pass


def _add_common_output_args(parser: argparse.ArgumentParser, default_aspect: str = "16:9") -> None:
    """Добавляет общие флаги формата кадра и частоты кадров во все подкоманды."""
    parser.add_argument(
        "--aspect",
        choices=ASPECT_CHOICES,
        default=default_aspect,
        help=f"Соотношение сторон кадра (по умолчанию: {default_aspect})",
    )
    parser.add_argument(
        "--height",
        type=int,
        choices=(720, 1080),
        default=1080,
        help="Базовое разрешение кадра: 720 или 1080 (по умолчанию: 1080)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Частота кадров выходного видео (по умолчанию: 30)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Создаёт корневой парсер аргументов командной строки и четыре независимых режима."""
    prog_name = Path(sys.executable).name if getattr(sys, "frozen", False) else "montage.py"
    parser = argparse.ArgumentParser(
        prog=prog_name,
        description="AI Montage — консольный ИИ-видеоредактор на базе FFmpeg.",
    )
    parser.add_argument(
        "--menu",
        action="store_true",
        help="Запустить пошаговое интерактивное меню в консоли",
    )
    subparsers = parser.add_subparsers(dest="command", required=False, metavar="РЕЖИМ")

    # 1. Режим assemble — автосклейка
    p_asm = subparsers.add_parser("assemble", help="Автосклейка видео и фото с переходами и битами")
    p_asm.add_argument("inputs", nargs="+", help="Папка или список видео- и фотофайлов")
    p_asm.add_argument("-o", "--output", default="assembled.mp4", help="Путь к выходному MP4-файлу")
    p_asm.add_argument("--music", help="Путь к фоновому музыкальному треку")
    p_asm.add_argument("--title", help="Текст вступительного титра")
    p_asm.add_argument("--outro", help="Текст финального титра (аутро)")
    p_asm.add_argument("--target", type=float, help="Целевая итоговая длительность ролика в секундах")
    p_asm.add_argument("--clip-len", type=float, default=4.0, help="Базовая длина каждого видеоклипа (сек)")
    p_asm.add_argument("--photo-len", type=float, default=3.5, help="Длительность показа каждого фото (сек)")
    p_asm.add_argument("--beat-sync", action="store_true", help="Синхронизировать склейки с битами музыки")
    p_asm.add_argument("--smart", action="store_true", help="Выбирать лучший фрагмент внутри каждого клипа")
    p_asm.add_argument(
        "--transition",
        choices=TRANSITION_CHOICES,
        default="fade",
        help="Тип видеоперехода xfade (по умолчанию: fade)",
    )
    p_asm.add_argument("--transition-dur", type=float, default=0.5, help="Желаемая длина перехода (сек)")
    p_asm.add_argument(
        "--order",
        choices=("name", "random", "as-is"),
        default="name",
        help="Порядок следования файлов (по умолчанию: name)",
    )
    p_asm.add_argument(
        "--fit",
        choices=("fill", "fit"),
        default="fill",
        help="Способ вписывания кадра: fill (обрезка) или fit (размытый фон)",
    )
    p_asm.add_argument("--mute-clips", action="store_true", help="Отключить оригинальный звук клипов")
    _add_common_output_args(p_asm, default_aspect="16:9")

    # 2. Режим highlights — нарезка лучших моментов
    p_hl = subparsers.add_parser("highlights", help="Поиск и нарезка лучших моментов из длинного видео")
    p_hl.add_argument("input", help="Путь к длинному видео (стрим, подкаст, лекция)")
    p_hl.add_argument("-o", "--output-dir", default="highlights_out", help="Папка для сохранения клипов и отчётов")
    p_hl.add_argument("--count", type=int, default=3, help="Количество лучших фрагментов (по умолчанию: 3)")
    p_hl.add_argument("--min-len", type=float, default=15.0, help="Минимальная длина фрагмента в секундах")
    p_hl.add_argument("--max-len", type=float, default=60.0, help="Максимальная длина фрагмента в секундах")
    p_hl.add_argument("--vertical", action="store_true", help="Экспортировать вертикальные клипы 9:16 (по лицу)")
    p_hl.add_argument("--captions", action="store_true", help="Вшить динамические субтитры стиля shorts")
    p_hl.add_argument("--keywords", default="", help="Ключевые слова через запятую для повышения приоритета")
    p_hl.add_argument("--reel", action="store_true", help="Дополнительно собрать общий ролик из всех клипов")
    p_hl.add_argument("--language", default=None, help="Код языка речи для Whisper (например: ru, en)")
    p_hl.add_argument(
        "--transition",
        choices=TRANSITION_CHOICES,
        default="fade",
        help="Переход при сборке --reel (по умолчанию: fade)",
    )
    _add_common_output_args(p_hl, default_aspect="16:9")

    # 3. Режим clean — чистка пауз, слов-паразитов и субтитры
    p_cln = subparsers.add_parser("clean", help="Удаление пауз, слов-паразитов и генерация субтитров")
    p_cln.add_argument("input", help="Путь к видео с речью")
    p_cln.add_argument("-o", "--output", default="cleaned.mp4", help="Путь к очищенному выходному видео")
    p_cln.add_argument("--threshold", type=float, default=None, help="Порог тишины в дБ (по умолчанию: авто)")
    p_cln.add_argument("--min-silence", type=float, default=0.4, help="Минимальная вырезаемая пауза (сек)")
    p_cln.add_argument("--pad", type=float, default=0.12, help="Отступ по краям речи в секундах")
    p_cln.add_argument("--remove-fillers", action="store_true", help="Вырезать слова-паразиты (ээ, хм, um, uh...)")
    p_cln.add_argument(
        "--punch-in",
        type=float,
        default=0.08,
        help="Коэффициент укрупнения каждого второго куска для маскировки склеек (по умолчанию: 0.08)",
    )
    p_cln.add_argument(
        "--caption-style",
        choices=("classic", "shorts"),
        default="classic",
        help="Стиль субтитров: classic или shorts (по умолчанию: classic)",
    )
    p_cln.add_argument("--no-burn", action="store_true", help="Не вшивать субтитры в видеопоток (только .srt)")
    p_cln.add_argument("--no-subs", action="store_true", help="Пропустить генерацию субтитров")
    p_cln.add_argument("--language", default=None, help="Код языка речи для Whisper (ru, en)")
    _add_common_output_args(p_cln, default_aspect="16:9")

    # 4. Режим generate — генеративный ролик с TTS и процедурным визуалом
    p_gen = subparsers.add_parser("generate", help="Генерация ролика по теме или текстовому сценарию")
    src_grp = p_gen.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--topic", help="Тема ролика для генерации сценария")
    src_grp.add_argument("--script", help="Путь к текстовому файлу сценария (сцены через пустую строку)")
    p_gen.add_argument("-o", "--output", default="generated.mp4", help="Путь к выходному видеофайлу")
    p_gen.add_argument("--scenes", type=int, default=5, help="Количество сцен при генерации по теме")
    p_gen.add_argument("--voice", default=None, help="Голос edge-tts (по умолчанию: авто по языку текста)")
    p_gen.add_argument("--images", default=None, help="Папка с пользовательскими картинками")
    p_gen.add_argument("--music", default=None, help="Фоновая музыка с приглушением под голос")
    p_gen.add_argument(
        "--style",
        choices=("shorts", "classic"),
        default="shorts",
        help="Стиль субтитров (по умолчанию: shorts)",
    )
    p_gen.add_argument(
        "--transition",
        choices=TRANSITION_CHOICES,
        default="dissolve",
        help="Переход между сценами (по умолчанию: dissolve)",
    )
    _add_common_output_args(p_gen, default_aspect="9:16")

    return parser


def _prompt(label: str, default: str = "") -> str:
    """Читает строку из консоли с очисткой кавычек (поддержка перетаскивания файлов в окно Windows)."""
    suffix = f" [{default}]" if default else ""
    raw = input(f"  {label}{suffix}: ").strip()
    cleaned = raw.strip('"').strip("'").strip()
    return cleaned if cleaned else default


def _prompt_yes_no(label: str, default_yes: bool = True) -> bool:
    """Читает ответ да/нет из консоли."""
    hint = "Д/н" if default_yes else "д/Н"
    ans = input(f"  {label} ({hint}): ").strip().lower()
    if not ans:
        return default_yes
    return ans in ("y", "yes", "д", "да", "1", "+")


def _build_interactive_argv() -> Optional[List[str]]:
    """Интерактивный мастер выбора режима (при запуске .exe двойным кликом или с флагом --menu)."""
    print("=" * 64)
    print("  AI Montage — Консольный ИИ-видеоредактор")
    print("=" * 64)
    print("  Выберите режим работы:")
    print("    1) assemble   — Автосклейка папки с видео и фото")
    print("    2) highlights — Нарезка лучших моментов (Shorts / Reels)")
    print("    3) clean      — Удаление пауз, слов-паразитов и субтитры")
    print("    4) generate   — Генерация ролика по теме или сценарию")
    print("    0) Выход / показать полную справку CLI")
    print("-" * 64)

    choice = input("  Ваш выбор [1-4, 0]: ").strip()
    if choice == "1":
        src = _prompt("Папка с видео/фото (можно перетащить сюда мышкой)")
        if not src:
            raise MontageError("Не указан путь к входной папке или файлу.")
        out = _prompt("Выходной файл", "assembled.mp4")
        music = _prompt("Музыкальный файл (Enter — без музыки)", "")
        title = _prompt("Вступительный титр (Enter — пропустить)", "")
        aspect = _prompt("Формат кадра (16:9 / 9:16 / 1:1 / 4:5)", "16:9")
        cmd = ["assemble", src, "-o", out, "--smart", "--transition", "random", "--aspect", aspect]
        if music:
            cmd.extend(["--music", music, "--beat-sync"])
        if title:
            cmd.extend(["--title", title])
        return cmd

    if choice == "2":
        src = _prompt("Путь к длинному видео (стрим / лекция / подкаст)")
        if not src:
            raise MontageError("Не указан путь к входному видео.")
        out_dir = _prompt("Папка для сохранения клипов", "highlights_out")
        count = _prompt("Сколько клипов нарезать", "3")
        vertical = _prompt_yes_no("Сделать вертикальными 9:16 (под Shorts/Reels)?", True)
        captions = _prompt_yes_no("Вшить динамические субтитры с подсветкой слова?", True)
        keywords = _prompt("Ключевые слова через запятую (Enter — авто)", "")
        cmd = ["highlights", src, "-o", out_dir, "--count", count, "--reel"]
        if vertical:
            cmd.append("--vertical")
        if captions:
            cmd.append("--captions")
        if keywords:
            cmd.extend(["--keywords", keywords])
        return cmd

    if choice == "3":
        src = _prompt("Путь к видео с речью")
        if not src:
            raise MontageError("Не указан путь к входному видео.")
        out = _prompt("Выходной файл", "cleaned.mp4")
        fillers = _prompt_yes_no("Вырезать слова-паразиты (эээ, хм, эм, um, uh)?", True)
        style = _prompt("Стиль субтитров (classic / shorts)", "classic")
        cmd = ["clean", src, "-o", out, "--caption-style", style]
        if fillers:
            cmd.append("--remove-fillers")
        return cmd

    if choice == "4":
        mode_src = _prompt("Введите тему ролика ИЛИ путь к .txt файлу сценария")
        if not mode_src:
            raise MontageError("Не указана тема или файл сценария.")
        out = _prompt("Выходной файл", "generated.mp4")
        aspect = _prompt("Формат кадра (9:16 / 16:9 / 1:1 / 4:5)", "9:16")
        music = _prompt("Фоновая музыка (Enter — без музыки)", "")
        if Path(mode_src).is_file():
            cmd = ["generate", "--script", mode_src, "-o", out, "--aspect", aspect]
        else:
            scenes = _prompt("Количество сцен", "5")
            cmd = ["generate", "--topic", mode_src, "--scenes", scenes, "-o", out, "--aspect", aspect]
        if music:
            cmd.extend(["--music", music])
        return cmd

    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Основная функция запуска CLI с перехватом прикладных ошибок и поддержкой интерактивного режима."""
    _configure_runtime_env()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    is_frozen_double_click = getattr(sys, "frozen", False) and len(raw_argv) == 0 and sys.stdin.isatty()
    use_menu = ("--menu" in raw_argv) or is_frozen_double_click

    parser = build_parser()

    try:
        if use_menu:
            built_argv = _build_interactive_argv()
            if built_argv is None:
                parser.print_help()
                return 0
            log_info(f"Запуск команды: {' '.join(built_argv)}")
            args = parser.parse_args(built_argv)
        else:
            args = parser.parse_args(raw_argv)
            if not args.command:
                parser.print_help()
                print("\nПодсказка: для пошагового меню запустите с флагом --menu")
                return 2

        ensure_ffmpeg()
        if args.command == "assemble":
            run_assemble(args)
        elif args.command == "highlights":
            if args.count < 1:
                raise MontageError("Параметр --count должен быть не меньше 1.")
            if args.min_len <= 0 or args.max_len < args.min_len:
                raise MontageError("Некорректный диапазон длительности: проверьте --min-len и --max-len.")
            run_highlights(args)
        elif args.command == "clean":
            if args.min_silence <= 0 or args.pad < 0 or args.punch_in < 0:
                raise MontageError("Параметры --min-silence, --pad и --punch-in должны быть неотрицательными.")
            run_clean(args)
        elif args.command == "generate":
            if args.scenes < 1:
                raise MontageError("Количество сцен --scenes должно быть не меньше 1.")
            run_generate(args)
        return 0
    except MontageError as exc:
        log_error(str(exc))
        return 1
    except KeyboardInterrupt:
        log_error("Работа прервана пользователем.")
        return 130
    finally:
        if is_frozen_double_click and sys.stdin.isatty():
            try:
                input("\nНажмите Enter для закрытия окна...")
            except EOFError:
                pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
