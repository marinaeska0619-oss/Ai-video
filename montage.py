#!/usr/bin/env python3
"""CLI-интерфейс приложения «AI Montage» (режимы: assemble | highlights | clean | generate)."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from aimontage.assemble import run_assemble
from aimontage.clean import run_clean
from aimontage.generate import run_generate
from aimontage.highlights import run_highlights
from aimontage.utils import MontageError, ensure_ffmpeg, log_error

TRANSITION_CHOICES = ("fade", "dissolve", "slideleft", "circleopen", "zoomin", "random", "none")
ASPECT_CHOICES = ("16:9", "9:16", "1:1", "4:5")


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
    parser = argparse.ArgumentParser(
        prog="montage.py",
        description="AI Montage — консольный ИИ-видеоредактор на базе FFmpeg.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="РЕЖИМ")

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Основная функция запуска CLI с перехватом прикладных ошибок."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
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


if __name__ == "__main__":
    sys.exit(main())
