"""Режим 3 (clean): удаление тишины и слов-паразитов, маскировка jump-cut (--punch-in) и субтитры."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .analysis import compute_loudness_windows, decode_mono_audio
from .speech import (
    TranscriptResult,
    TranscriptSegment,
    compute_file_sha256,
    save_transcription_cache,
    transcribe,
)
from .utils import (
    MediaInfo,
    MontageError,
    TempWorkDir,
    WordTiming,
    escape_filter_path,
    find_font_bold,
    log_info,
    log_warn,
    probe_media,
    resolve_dimensions,
    round_even,
    run_ffmpeg,
    save_json_report,
    standard_encode_args,
    write_ass,
    write_srt,
)

FILLER_EXACT = {
    "э", "ээ", "эээ", "эм", "эмм", "мм", "ммм", "хм", "хмм", "аэ", "нуу",
    "um", "umm", "uh", "uhh", "erm", "er", "hmm", "hm",
}
FILLER_REGEX = re.compile(r"^(э+|э+м+|м{2,}|х+м+|а+э+|u+m+|u+h+|e+r+m*|h+m+)$", re.IGNORECASE)


def _is_filler_word(raw_word: str) -> bool:
    cleaned = re.sub(r"[^\w]", "", raw_word.lower().replace("ё", "е"))
    if not cleaned:
        return False
    return cleaned in FILLER_EXACT or bool(FILLER_REGEX.match(cleaned))


def _detect_speech_intervals(
    db_smooth: np.ndarray,
    window_sec: float,
    total_duration: float,
    threshold_db: float,
    min_silence: float,
    pad: float,
) -> List[Tuple[float, float]]:
    """
    Находит интервалы активной речи по сглаженной громкости (20 мс):
    паузы короче min_silence сохраняются, длиннее — вырезаются, по краям речи оставляется pad.
    """
    if db_smooth.size == 0:
        return [(0.0, total_duration)]

    active = db_smooth >= threshold_db
    raw_speech: List[Tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0

    for idx, is_loud in enumerate(active):
        t0 = idx * window_sec
        if is_loud and not in_speech:
            seg_start = t0
            in_speech = True
        elif not is_loud and in_speech:
            raw_speech.append((seg_start, t0))
            in_speech = False

    if in_speech:
        raw_speech.append((seg_start, min(total_duration, db_smooth.size * window_sec)))

    if not raw_speech:
        return []

    # Объединяем соседние речевые участки, если пауза между ними строго меньше min_silence
    merged_pauses: List[Tuple[float, float]] = [raw_speech[0]]
    for s, e in raw_speech[1:]:
        prev_s, prev_e = merged_pauses[-1]
        if s - prev_e < min_silence:
            merged_pauses[-1] = (prev_s, e)
        else:
            merged_pauses.append((s, e))

    # Расширяем каждый участок на pad с обеих сторон и повторно сливаем пересечения
    padded: List[Tuple[float, float]] = []
    for s, e in merged_pauses:
        ps = max(0.0, s - pad)
        pe = min(total_duration, e + pad)
        if pe - ps < 0.06:
            continue
        if padded and ps <= padded[-1][1] + 0.02:
            padded[-1] = (padded[-1][0], max(padded[-1][1], pe))
        else:
            padded.append((round(ps, 4), round(pe, 4)))

    return padded


def _subtract_exclusions(
    intervals: Sequence[Tuple[float, float]],
    exclusions: Sequence[Tuple[float, float]],
    min_keep_len: float = 0.08,
) -> List[Tuple[float, float]]:
    """Вычитает таймкоды слов-паразитов из списка сохраняемых интервалов речи."""
    result = list(intervals)
    for ex_s, ex_e in exclusions:
        if ex_e <= ex_s:
            continue
        updated: List[Tuple[float, float]] = []
        for s, e in result:
            if ex_e <= s or ex_s >= e:
                updated.append((s, e))
            else:
                if ex_s - s >= min_keep_len:
                    updated.append((round(s, 4), round(ex_s, 4)))
                if e - ex_e >= min_keep_len:
                    updated.append((round(ex_e, 4), round(e, 4)))
        result = updated
    return result


def _render_jumpcut_chunk(
    info: MediaInfo,
    segments: Sequence[Tuple[float, float]],
    start_global_idx: int,
    out_w: int,
    out_h: int,
    fps: int,
    punch_in: float,
    out_path: Path,
    work_dir: Path,
    apply_loudnorm: bool,
) -> None:
    """Рендерит пакет речевых фрагментов через trim/atrim + concat с 12 мс фейдами и punch-in."""
    k = len(segments)
    zoom_w = round_even(out_w * (1.0 + max(0.0, punch_in)))
    zoom_h = round_even(out_h * (1.0 + max(0.0, punch_in)))
    fade_d = 0.012  # 12 мс аудио-фейд на каждом стыке против щелчков

    lines: List[str] = []
    for local_i, (s, e) in enumerate(segments):
        dur = max(0.05, e - s)
        g_idx = start_global_idx + local_i
        use_zoom = punch_in > 0.001 and (g_idx % 2 == 1)
        sw = zoom_w if use_zoom else out_w
        sh = zoom_h if use_zoom else out_h

        lines.append(
            f"[0:v]trim=start={s:.4f}:end={e:.4f},setpts=PTS-STARTPTS,fps={fps},"
            f"scale={sw}:{sh}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},setsar=1,format=yuv420p[v{local_i}]"
        )
        fo_start = max(0.0, dur - fade_d)
        eff_fade = min(fade_d, dur * 0.45)
        lines.append(
            f"[0:a]atrim=start={s:.4f}:end={e:.4f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d={eff_fade:.4f},afade=t=out:st={fo_start:.4f}:d={eff_fade:.4f}[a{local_i}]"
        )

    pairs = "".join(f"[v{i}][a{i}]" for i in range(k))
    if apply_loudnorm:
        lines.append(f"{pairs}concat=n={k}:v=1:a=1[outv][cata]")
        lines.append("[cata]loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]")
    else:
        lines.append(f"{pairs}concat=n={k}:v=1:a=1[outv][outa]")

    fc = ";\n".join(lines)
    out_args = ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(out_path)]
    run_ffmpeg(["-i", str(info.path)], out_args, filter_complex=fc, work_dir=work_dir, desc="монтаж jump-cut")


def _remap_words_for_offline(
    orig_words: Sequence[WordTiming],
    kept_intervals: Sequence[Tuple[float, float]],
) -> TranscriptResult:
    """Пересчитывает тайминги слов в новую шкалу времени (только для офлайн-режима без сети)."""
    remapped: List[WordTiming] = []
    cursor = 0.0
    for ks, ke in kept_intervals:
        for w in orig_words:
            if _is_filler_word(w.word):
                continue
            mid = 0.5 * (w.start + w.end)
            if ks <= mid <= ke:
                ns = max(cursor, cursor + (w.start - ks))
                ne = min(cursor + (ke - ks), cursor + (w.end - ks))
                if ne > ns + 0.03:
                    remapped.append(WordTiming(word=w.word, start=round(ns, 3), end=round(ne, 3)))
        cursor += ke - ks

    segs: List[TranscriptSegment] = []
    if remapped:
        segs.append(
            TranscriptSegment(
                start=remapped[0].start,
                end=remapped[-1].end,
                text=" ".join(w.word for w in remapped),
                words=remapped,
            )
        )
    return TranscriptResult(language="ru", segments=segs, words=remapped, cached=True)


def run_clean(args: argparse.Namespace) -> Path:
    """Точка входа режима clean."""
    in_path = Path(args.input).resolve()
    info = probe_media(in_path)
    if not info.has_video:
        raise MontageError(f"Во входном файле нет видеопотока: {in_path}")
    if not info.has_audio:
        raise MontageError(f"В видео {in_path.name} отсутствует звуковая дорожка — очистка пауз невозможна.")

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Если --aspect не переопределён явно, сохраняем ориентацию исходника или используем выбранный флаг
    out_w, out_h = resolve_dimensions(args.aspect, args.height)
    fps = int(args.fps)

    log_info(f"Режим CLEAN: анализ громкости {in_path.name} (длительность {info.duration:.2f} с)...")
    audio_16k = decode_mono_audio(in_path, sample_rate=16000)
    _, db_smooth, auto_thresh = compute_loudness_windows(
        audio_16k,
        sample_rate=16000,
        window_ms=20.0,
        smooth_windows=5,
    )
    used_thresh = float(args.threshold) if args.threshold is not None else auto_thresh
    thresh_mode = "manual" if args.threshold is not None else "auto"
    log_info(f"Порог речи: {used_thresh:.1f} дБ ({thresh_mode}, автопорог={auto_thresh:.1f} дБ).")

    kept = _detect_speech_intervals(
        db_smooth=db_smooth,
        window_sec=0.020,
        total_duration=info.duration,
        threshold_db=used_thresh,
        min_silence=args.min_silence,
        pad=args.pad,
    )
    if not kept:
        log_warn("Ни один участок не превысил порог громкости — сохраняется исходное видео целиком.")
        kept = [(0.0, info.duration)]

    removed_fillers: List[Dict[str, Any]] = []
    orig_tr: Optional[TranscriptResult] = None
    if args.remove_fillers:
        log_info("Поиск слов-паразитов через faster-whisper (--remove-fillers)...")
        orig_tr = transcribe(in_path, language=args.language)
        exclusions: List[Tuple[float, float]] = []
        for w in orig_tr.words:
            if _is_filler_word(w.word):
                # Небольшой внутренний отступ 15 мс, чтобы не задеть соседние согласные
                fs = max(0.0, w.start + 0.015)
                fe = max(fs, w.end - 0.015)
                if fe > fs:
                    exclusions.append((fs, fe))
                    removed_fillers.append(
                        {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
                    )
        if exclusions:
            kept = _subtract_exclusions(kept, exclusions)
            log_info(f"Вырезано слов-паразитов: {len(removed_fillers)}.")
        else:
            log_info("Слова-паразиты не обнаружены.")

    if not kept:
        raise MontageError("После удаления пауз и слов-паразитов не осталось ни одного фрагмента речи.")

    log_info(f"Сборка {len(kept)} речевых кусков (аудио-фейды 12 мс, punch-in={args.punch_in:.2f})...")

    with TempWorkDir(prefix="aimontage_clean_") as work_dir:
        cleaned_video = work_dir / "cleaned_master.mp4"
        chunk_size = 18  # Ограничиваем размер графа для стабильной работы на 1 ГБ RAM

        if len(kept) <= chunk_size:
            _render_jumpcut_chunk(
                info=info,
                segments=kept,
                start_global_idx=0,
                out_w=out_w,
                out_h=out_h,
                fps=fps,
                punch_in=args.punch_in,
                out_path=cleaned_video,
                work_dir=work_dir,
                apply_loudnorm=True,
            )
        else:
            part_files: List[Path] = []
            for start_i in range(0, len(kept), chunk_size):
                sub_segs = kept[start_i : start_i + chunk_size]
                part_p = work_dir / f"clean_part_{start_i:04d}.mp4"
                _render_jumpcut_chunk(
                    info=info,
                    segments=sub_segs,
                    start_global_idx=start_i,
                    out_w=out_w,
                    out_h=out_h,
                    fps=fps,
                    punch_in=args.punch_in,
                    out_path=part_p,
                    work_dir=work_dir,
                    apply_loudnorm=False,
                )
                part_files.append(part_p)

            in_args: List[str] = []
            for pf in part_files:
                in_args.extend(["-i", str(pf)])
            pairs = "".join(f"[{i}:v][{i}:a]" for i in range(len(part_files)))
            fc_merge = (
                f"{pairs}concat=n={len(part_files)}:v=1:a=1[outv][cata];"
                f"[cata]loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]"
            )
            run_ffmpeg(
                in_args,
                ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(cleaned_video)],
                filter_complex=fc_merge,
                work_dir=work_dir,
                desc="финальная склейка пакетов clean",
            )

        srt_path = out_path.with_suffix(".srt")
        if args.no_subs:
            shutil.copy2(cleaned_video, out_path)
            write_srt([], srt_path, style=args.caption_style)
            subs_words_count = 0
        else:
            # В полностью офлайн-режиме при наличии исходной транскрипции сохраняем точный ремаппинг в кэш
            import os

            if os.environ.get("AIMONTAGE_OFFLINE") == "1" and orig_tr is not None and orig_tr.words:
                clean_hash = compute_file_sha256(cleaned_video)
                remapped_res = _remap_words_for_offline(orig_tr.words, kept)
                save_transcription_cache(clean_hash, remapped_res, language=args.language)

            log_info("Повторная транскрипция очищенного видео для точных субтитров...")
            clean_tr = transcribe(cleaned_video, language=args.language)
            subs_words_count = len(clean_tr.words)
            write_srt(clean_tr.words, srt_path, style=args.caption_style)

            if args.no_burn or not clean_tr.words:
                shutil.copy2(cleaned_video, out_path)
            else:
                log_info(f"Вшивание субтитров (стиль: {args.caption_style}) в кадр...")
                ass_path = write_ass(
                    clean_tr.words,
                    work_dir / "clean_subs.ass",
                    out_w,
                    out_h,
                    style=args.caption_style,
                )
                _, fonts_dir = find_font_bold()
                esc_ass = escape_filter_path(ass_path)
                esc_fd = escape_filter_path(fonts_dir)
                fc_burn = f"[0:v]ass=filename='{esc_ass}':fontsdir='{esc_fd}',format=yuv420p[outv]"
                run_ffmpeg(
                    ["-i", str(cleaned_video)],
                    [
                        "-map", "[outv]", "-map", "0:a",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-r", str(fps),
                        "-c:a", "copy", "-movflags", "+faststart", str(out_path),
                    ],
                    filter_complex=fc_burn,
                    work_dir=work_dir,
                    desc="вшивание субтитров",
                )

    final_info = probe_media(out_path)
    dur_before = round(info.duration, 3)
    dur_after = round(final_info.duration, 3)
    removed_sec = round(max(0.0, dur_before - dur_after), 3)
    removed_pct = round((removed_sec / dur_before * 100.0) if dur_before > 0 else 0.0, 2)

    report = {
        "mode": "clean",
        "input": str(in_path),
        "output": str(out_path),
        "srt": str(srt_path),
        "duration_before_sec": dur_before,
        "duration_after_sec": dur_after,
        "removed_sec": removed_sec,
        "removed_percent": removed_pct,
        "threshold_db": used_thresh,
        "threshold_mode": thresh_mode,
        "auto_threshold_db": auto_thresh,
        "min_silence_sec": args.min_silence,
        "pad_sec": args.pad,
        "punch_in": args.punch_in,
        "kept_segments_count": len(kept),
        "kept_segments": [[round(s, 3), round(e, 3)] for s, e in kept],
        "remove_fillers_enabled": bool(args.remove_fillers),
        "fillers_removed_count": len(removed_fillers),
        "fillers_removed": removed_fillers,
        "caption_style": args.caption_style,
        "subtitles_burned": (not args.no_burn) and (not args.no_subs) and subs_words_count > 0,
        "subtitle_words_count": subs_words_count,
    }
    report_path = save_json_report(out_path, report)
    log_info(
        f"Готово! До: {dur_before:.2f} с -> После: {dur_after:.2f} с "
        f"(удалено {removed_sec:.2f} с / {removed_pct:.1f}%). Отчёт: {report_path.name}"
    )
    return out_path
