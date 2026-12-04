"""Режим 1 (assemble): интеллектуальная автосклейка видео и фотографий под бит и хронометраж."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analysis import BeatInfo, analyze_video_profile, detect_beats, select_best_segment
from .utils import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    MediaInfo,
    MontageError,
    TempWorkDir,
    WordTiming,
    clamp_transition_duration,
    concat_with_transitions,
    finalize_video,
    log_info,
    log_warn,
    normalize_video_clip,
    probe_media,
    render_photo_ken_burns,
    resolve_dimensions,
    save_json_report,
    write_srt,
)

SUPPORTED_MEDIA = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
KEN_BURNS_DIRECTIONS = ("zoom_in", "zoom_out", "pan_right", "pan_left")


def _collect_media_files(raw_inputs: List[str], order: str) -> List[Path]:
    """Собирает видео и фото из списка путей и папок, сортируя согласно --order."""
    collected: List[Path] = []
    for raw in raw_inputs:
        p = Path(raw)
        if not p.exists():
            raise MontageError(f"Входной путь не существует: {p}")
        if p.is_dir():
            dir_files = sorted(
                (f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_MEDIA),
                key=lambda x: x.name.lower(),
            )
            collected.extend(dir_files)
        elif p.is_file():
            if p.suffix.lower() not in SUPPORTED_MEDIA:
                raise MontageError(f"Неподдерживаемый формат файла: {p.name}")
            collected.append(p)

    if not collected:
        raise MontageError("Не найдено ни одного поддерживаемого видео или фото для склейки.")

    if order == "name":
        collected.sort(key=lambda x: x.name.lower())
    elif order == "random":
        random.shuffle(collected)
    # При order == 'as-is' сохраняем исходный порядок аргументов
    return collected


def _allocate_target_durations(
    infos: List[MediaInfo],
    target_total: Optional[float],
    default_clip_len: float,
    default_photo_len: float,
    tr_dur: float,
) -> List[float]:
    """
    Распределяет целевую длительность (--target) между клипами с учётом нахлёста переходов.
    Если короткий видеоклип не может взять свою долю, остаток перераспределяется длинным клипам.
    """
    n = len(infos)
    if target_total is None or target_total <= 0:
        durs: List[float] = []
        for inf in infos:
            if inf.is_image:
                durs.append(max(0.5, default_photo_len))
            else:
                durs.append(max(0.3, min(inf.duration, default_clip_len)))
        return durs

    total_needed = max(0.5 * n, target_total + max(0, n - 1) * tr_dur)
    max_caps: List[float] = [
        max(default_photo_len * 4.0, total_needed) if inf.is_image else max(0.2, inf.duration)
        for inf in infos
    ]

    alloc = [0.0] * n
    active = set(range(n))
    remaining = total_needed

    while active:
        share = remaining / len(active)
        short_indices = [idx for idx in active if max_caps[idx] < share - 1e-6]
        if not short_indices:
            for idx in active:
                alloc[idx] = share
            break
        for idx in short_indices:
            alloc[idx] = max_caps[idx]
            remaining -= max_caps[idx]
            active.remove(idx)

    if sum(alloc) < total_needed - 0.25:
        log_warn(
            f"Суммарная длина исходников меньше запрошенного --target {target_total:.1f} с; "
            "используется максимальная доступная длина клипов."
        )

    return [max(0.25, d) for d in alloc]


def _apply_beat_sync_durations(
    infos: List[MediaInfo],
    base_durations: List[float],
    beat_info: BeatInfo,
    tr_dur: float,
) -> List[float]:
    """
    Подгоняет длину каждого куска под сетку битов: d_i = k * период + длительность_перехода,
    чтобы каждый переход начинался ровно на музыкальную долю.
    """
    period = max(0.2, beat_info.period)
    synced: List[float] = []
    n = len(infos)

    for i, (inf, desired) in enumerate(zip(infos, base_durations)):
        overlap = tr_dur if i < n - 1 else 0.0
        k = max(1, int(round(max(0.1, desired - overlap) / period)))
        if not inf.is_image:
            max_k = int(math.floor(max(0.0, inf.duration - overlap) / period))
            if max_k >= 1:
                k = min(k, max_k)
            else:
                # Клип короче одного периода бита — берём целиком
                synced.append(max(0.25, inf.duration))
                continue
        synced.append(round(k * period + overlap, 4))

    return synced


def run_assemble(args: argparse.Namespace) -> Path:
    """Точка входа режима assemble."""
    out_path = Path(args.output).resolve()
    out_w, out_h = resolve_dimensions(args.aspect, args.height)
    fps = int(args.fps)

    log_info(f"Режим ASSEMBLE: сбор медиафайлов ({args.aspect}, {out_w}x{out_h}@{fps}fps)...")
    media_paths = _collect_media_files(args.inputs, args.order)
    infos = [probe_media(p) for p in media_paths]
    log_info(f"Найдено элементов: {len(infos)} (видео и фото).")

    music_path: Optional[Path] = Path(args.music).resolve() if args.music else None
    if music_path is not None and not music_path.is_file():
        raise MontageError(f"Файл музыки не найден: {music_path}")

    beat_sync = bool(args.beat_sync)
    if beat_sync and music_path is None:
        log_warn("Флаг --beat-sync требует указания --music; синхронизация по битам отключена.")
        beat_sync = False

    beat_info: Optional[BeatInfo] = None
    if beat_sync and music_path is not None:
        log_info(f"Анализ темпа и фазы битов трека {music_path.name}...")
        beat_info = detect_beats(music_path)
        log_info(
            f"Темп музыки: {beat_info.bpm:.1f} BPM (период {beat_info.period:.3f} с, "
            f"первый бит на {beat_info.first_beat:.3f} с)."
        )

    # Предварительная оценка безопасной длины перехода
    avail_for_tr = [args.photo_len if inf.is_image else inf.duration for inf in infos]
    est_tr = clamp_transition_duration(avail_for_tr, args.transition_dur, args.transition)
    if beat_info is not None and est_tr > 0:
        est_tr = min(est_tr, 0.45 * beat_info.period)

    alloc_durations = _allocate_target_durations(
        infos=infos,
        target_total=args.target,
        default_clip_len=args.clip_len,
        default_photo_len=args.photo_len,
        tr_dur=est_tr,
    )

    if beat_info is not None:
        alloc_durations = _apply_beat_sync_durations(infos, alloc_durations, beat_info, est_tr)

    decisions: List[Dict[str, Any]] = []
    any_clip_audio = False

    with TempWorkDir(prefix="aimontage_assemble_") as work_dir:
        norm_clips: List[Path] = []
        photo_counter = 0

        for idx, (inf, clip_dur) in enumerate(zip(infos, alloc_durations), start=1):
            norm_out = work_dir / f"norm_{idx:03d}.mp4"
            if inf.is_image:
                kb_dir = KEN_BURNS_DIRECTIONS[photo_counter % len(KEN_BURNS_DIRECTIONS)]
                photo_counter += 1
                log_info(f"[{idx}/{len(infos)}] Фото {inf.path.name}: Ken Burns ({kb_dir}, {clip_dur:.2f} с)...")
                render_photo_ken_burns(
                    image_path=inf.path,
                    out_path=norm_out,
                    duration=clip_dur,
                    out_w=out_w,
                    out_h=out_h,
                    fps=fps,
                    work_dir=work_dir,
                    direction=kb_dir,
                )
                decisions.append(
                    {
                        "index": idx,
                        "file": str(inf.path),
                        "type": "photo",
                        "duration": round(clip_dur, 3),
                        "ken_burns": kb_dir,
                    }
                )
            else:
                start_sec = 0.0
                smart_meta: Optional[Dict[str, Any]] = None
                if args.smart and inf.duration > clip_dur + 0.15:
                    log_info(f"[{idx}/{len(infos)}] Умный анализ кадров {inf.path.name}...")
                    prof = analyze_video_profile(inf.path)
                    best = select_best_segment(prof, clip_dur)
                    start_sec = best.start
                    smart_meta = {
                        "score": best.score,
                        "motion_z": best.motion_z,
                        "sharpness_z": best.sharpness_z,
                        "exposure_penalty": best.exposure_penalty,
                        "scene_cuts_in_window": best.scene_cuts_in_window,
                    }
                    log_info(
                        f"  -> выбран фрагмент {best.start:.2f}–{best.end:.2f} с (оценка {best.score:+.2f})"
                    )
                else:
                    log_info(f"[{idx}/{len(infos)}] Нормализация клипа {inf.path.name} ({clip_dur:.2f} с)...")

                has_usable_audio = inf.has_audio and not args.mute_clips
                any_clip_audio = any_clip_audio or has_usable_audio

                normalize_video_clip(
                    info=inf,
                    out_path=norm_out,
                    start=start_sec,
                    duration=clip_dur,
                    out_w=out_w,
                    out_h=out_h,
                    fps=fps,
                    work_dir=work_dir,
                    fit=args.fit,
                    mute=args.mute_clips,
                )
                decisions.append(
                    {
                        "index": idx,
                        "file": str(inf.path),
                        "type": "video",
                        "source_duration": round(inf.duration, 3),
                        "rotation_applied": inf.rotation,
                        "had_audio": inf.has_audio,
                        "silence_injected": (not inf.has_audio) or bool(args.mute_clips),
                        "selected_start": round(start_sec, 3),
                        "selected_duration": round(clip_dur, 3),
                        "smart_metrics": smart_meta,
                    }
                )
            norm_clips.append(norm_out)

        log_info(f"Склейка {len(norm_clips)} клипов (переход: {args.transition})...")
        joined_path = work_dir / "joined_raw.mp4"
        joined_dur, eff_tr, starts, tr_list = concat_with_transitions(
            clip_paths=norm_clips,
            out_path=joined_path,
            fps=fps,
            work_dir=work_dir,
            transition=args.transition,
            requested_tr_dur=est_tr if args.transition != "none" else 0.0,
        )

        log_info("Финальная обработка: титры, сведение музыки и нормализация громкости (-15 LUFS)...")
        final_info = finalize_video(
            assembled_video=joined_path,
            output_path=out_path,
            out_w=out_w,
            out_h=out_h,
            fps=fps,
            work_dir=work_dir,
            title_text=args.title,
            outro_text=args.outro,
            music_path=music_path,
            music_start=beat_info.first_beat if beat_info is not None else 0.0,
            duck_music=any_clip_audio and not args.mute_clips,
            replace_audio_with_music=bool(args.mute_clips) or not any_clip_audio,
        )

    # Сохраняем .srt рядом с видео (титры/аутро, если заданы)
    srt_words: List[WordTiming] = []
    if args.title:
        srt_words.append(WordTiming(word=args.title, start=0.0, end=min(2.4, final_info.duration)))
    if args.outro and final_info.duration > 2.5:
        srt_words.append(
            WordTiming(
                word=args.outro,
                start=max(0.0, final_info.duration - 2.4),
                end=final_info.duration,
            )
        )
    srt_path = write_srt(srt_words, out_path.with_suffix(".srt"), style="classic")

    report = {
        "mode": "assemble",
        "output": str(out_path),
        "srt": str(srt_path),
        "resolution": f"{out_w}x{out_h}",
        "aspect": args.aspect,
        "fps": fps,
        "duration_sec": round(final_info.duration, 3),
        "target_requested_sec": args.target,
        "smart_selection": bool(args.smart),
        "beat_sync": (
            {
                "enabled": True,
                "bpm": beat_info.bpm,
                "period_sec": beat_info.period,
                "first_beat_sec": beat_info.first_beat,
            }
            if beat_info
            else {"enabled": False}
        ),
        "transition": {
            "requested": args.transition,
            "effective_duration_sec": round(eff_tr, 4),
            "applied": tr_list,
        },
        "clip_timeline_starts": [round(s, 3) for s in starts],
        "clips": decisions,
    }
    report_path = save_json_report(out_path, report)
    log_info(f"Готово! Видео: {out_path} ({final_info.duration:.2f} с), отчёт: {report_path.name}")
    return out_path
