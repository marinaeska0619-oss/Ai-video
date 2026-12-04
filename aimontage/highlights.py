"""Режим 2 (highlights): автоматический поиск и нарезка лучших моментов из длинных видео."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .analysis import (
    VideoProfile,
    analyze_video_profile,
    compute_loudness_windows,
    decode_mono_audio,
    detect_face_center,
)
from .llm import PROMPT_2_HIGHLIGHTS, chat_json, is_llm_configured
from .speech import TranscriptSegment, transcribe
from .utils import (
    MontageError,
    TempWorkDir,
    WordTiming,
    concat_with_transitions,
    finalize_video,
    log_info,
    log_warn,
    normalize_video_clip,
    probe_media,
    resolve_dimensions,
    save_json_report,
    shift_words,
    write_ass,
    write_srt,
)

EMOTIONAL_STEMS_RU = (
    "секрет", "главн", "важн", "невероят", "шок", "ошибк", "никогда", "всегда",
    "лучш", "худш", "проблем", "решени", "честн", "представь", "внимани", "крут",
    "почему", "удивитель", "реальн", "деньг", "итог", "вывод", "лайфхак", "прорыв",
)

EMOTIONAL_WORDS_EN = {
    "secret", "important", "incredible", "amazing", "shocking", "mistake", "never",
    "always", "best", "worst", "problem", "solution", "truth", "honestly", "imagine",
    "crazy", "why", "breakthrough", "key", "hack",
}

INCOMPLETE_ENDINGS = {
    "и", "а", "но", "или", "что", "чтобы", "который", "которая", "которые",
    "потому", "если", "когда", "and", "but", "or", "because", "that", "which", "if",
}


@dataclass
class HighlightCandidate:
    """Кандидат на яркий фрагмент с вычисленными признаками и оценкой."""

    cand_id: int
    start: float
    end: float
    text: str
    score: float
    title: str
    reason: str
    features: Dict[str, Any]


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?…][»\"')]*$", text.strip()))


def _is_complete_thought(seg_start_idx: int, segments: Sequence[TranscriptSegment], text: str) -> bool:
    """Проверяет законченность мысли: начало после конца предложения/паузы и завершение точкой/!/?."""
    if not _ends_sentence(text):
        return False
    words = re.findall(r"[\w]+", text.lower())
    if not words or words[-1] in INCOMPLETE_ENDINGS:
        return False
    if seg_start_idx == 0:
        return True
    prev_seg = segments[seg_start_idx - 1]
    gap = segments[seg_start_idx].start - prev_seg.end
    return _ends_sentence(prev_seg.text) or gap >= 0.35


def _make_heuristic_hook_title(text: str, keywords: Sequence[str]) -> str:
    """Формирует короткий заголовок-«крючок» (3–6 слов) из самого цепляющего предложения фрагмента."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()]
    best_sent = sentences[0] if sentences else text.strip()
    best_s_score = -1e9
    for s in sentences:
        low = s.lower()
        w_cnt = len(s.split())
        s_score = 0.0
        if any(kw and kw in low for kw in keywords):
            s_score += 5.0
        if "?" in s:
            s_score += 2.5
        if "!" in s:
            s_score += 1.5
        if any(tok.startswith(st) for tok in re.findall(r"[\w]+", low) for st in EMOTIONAL_STEMS_RU):
            s_score += 2.0
        if w_cnt < 3:
            s_score -= 3.0
        if s_score > best_s_score:
            best_s_score = s_score
            best_sent = s

    cleaned = re.sub(r"^[—–\-\s,;:]+", "", best_sent)
    words = cleaned.split()
    snippet = " ".join(words[:5])
    snippet = re.sub(r"[,:;—–\-]+$", "", snippet)
    if len(words) > 5 and not re.search(r"[!?…]$", snippet):
        snippet += "..."
    return snippet or "Главный момент"


def _build_candidates(
    segments: Sequence[TranscriptSegment],
    all_words: Sequence[WordTiming],
    min_len: float,
    max_len: float,
    loud_times: np.ndarray,
    loud_z: np.ndarray,
    vid_prof: VideoProfile,
    mot_z: np.ndarray,
    keywords: Sequence[str],
) -> List[HighlightCandidate]:
    """Строит и оценивает кандидатов из целых фраз Whisper длиной [min_len, max_len]."""
    candidates: List[HighlightCandidate] = []
    n_seg = len(segments)
    if n_seg == 0:
        return []

    for strict_sentence_end in (True, False):
        cid = 0
        for i in range(n_seg):
            s_time = segments[i].start
            texts: List[str] = []
            for j in range(i, n_seg):
                e_time = segments[j].end
                dur = e_time - s_time
                texts.append(segments[j].text.strip())
                if dur > max_len:
                    break
                if dur < min_len:
                    continue
                joined_text = " ".join(texts)
                if strict_sentence_end and not _ends_sentence(joined_text):
                    continue

                # Считаем признаки кандидата
                win_words = [w for w in all_words if w.end > s_time and w.start < e_time]
                word_count = max(len(win_words), len(joined_text.split()))
                wps = word_count / max(0.5, dur)

                # 90-й перцентиль z-оценки громкости
                if loud_times.size > 0:
                    l_mask = (loud_times >= s_time) & (loud_times <= e_time)
                    loud_p90 = float(np.percentile(loud_z[l_mask], 90)) if np.any(l_mask) else 0.0
                else:
                    loud_p90 = 0.0

                # Средняя z-оценка движения в кадре
                if vid_prof.timestamps.size > 0:
                    m_mask = (vid_prof.timestamps >= s_time) & (vid_prof.timestamps <= e_time)
                    motion_val = float(np.mean(mot_z[m_mask])) if np.any(m_mask) else 0.0
                else:
                    motion_val = 0.0

                exclam_q = joined_text.count("!") + joined_text.count("?")
                tokens_low = re.findall(r"[\w]+", joined_text.lower())
                emo_hits = sum(
                    1
                    for tok in tokens_low
                    if tok in EMOTIONAL_WORDS_EN or any(tok.startswith(st) for st in EMOTIONAL_STEMS_RU)
                )
                kw_hits = sum(1 for kw in keywords if kw and kw in joined_text.lower())
                complete_bonus = 1.5 if _is_complete_thought(i, segments, joined_text) else 0.0

                # Бонус за энергичный темп речи (~2.0..3.8 слов/с)
                pace_score = max(0.0, 1.2 - abs(wps - 2.7) * 0.45)

                score = (
                    1.25 * loud_p90
                    + 0.90 * pace_score
                    + 0.55 * min(4, exclam_q)
                    + 0.75 * min(5, emo_hits)
                    + 2.10 * kw_hits
                    + 0.65 * motion_val
                    + complete_bonus
                )

                reason_parts: List[str] = []
                if complete_bonus > 0:
                    reason_parts.append("законченная мысль")
                if kw_hits > 0:
                    reason_parts.append(f"ключевые слова ({kw_hits})")
                if emo_hits > 0:
                    reason_parts.append(f"эмоциональная лексика ({emo_hits})")
                if exclam_q > 0:
                    reason_parts.append(f"интонационные акценты !/? ({exclam_q})")
                if loud_p90 > 0.4:
                    reason_parts.append(f"высокая энергия голоса (z90={loud_p90:+.2f})")
                reason_parts.append(f"темп {wps:.1f} сл/с")

                candidates.append(
                    HighlightCandidate(
                        cand_id=cid,
                        start=round(s_time, 3),
                        end=round(e_time, 3),
                        text=joined_text,
                        score=round(score, 3),
                        title=_make_heuristic_hook_title(joined_text, keywords),
                        reason=", ".join(reason_parts),
                        features={
                            "loudness_z_p90": round(loud_p90, 3),
                            "words_per_sec": round(wps, 2),
                            "exclam_question_count": exclam_q,
                            "emotional_words": emo_hits,
                            "keyword_hits": kw_hits,
                            "motion_z": round(motion_val, 3),
                            "complete_thought_bonus": complete_bonus,
                        },
                    )
                )
                cid += 1

        if candidates:
            break

    # Если всё видео короче min_len, создаём единственный кандидат по всей речи
    if not candidates and segments:
        full_text = " ".join(s.text.strip() for s in segments)
        candidates.append(
            HighlightCandidate(
                cand_id=0,
                start=round(segments[0].start, 3),
                end=round(segments[-1].end, 3),
                text=full_text,
                score=5.0,
                title=_make_heuristic_hook_title(full_text, keywords),
                reason="единственный доступный речевой фрагмент (короче min-len)",
                features={"complete_thought_bonus": 1.0},
            )
        )

    return candidates


def _rerank_with_llm(candidates: List[HighlightCandidate], count: int, keywords: Sequence[str]) -> str:
    """При наличии LLM переоценивает топ-кандидатов через Промпт №2; возвращает метод ('llm' или 'heuristic')."""
    if not is_llm_configured() or not candidates:
        return "heuristic"

    top_pool = sorted(candidates, key=lambda c: c.score, reverse=True)[:24]
    user_payload = {
        "target_count": count,
        "keywords": list(keywords),
        "candidates": [
            {
                "id": c.cand_id,
                "start": c.start,
                "end": c.end,
                "duration": round(c.end - c.start, 2),
                "heuristic_score": c.score,
                "text": c.text,
            }
            for c in top_pool
        ],
    }
    resp = chat_json(PROMPT_2_HIGHLIGHTS, json.dumps(user_payload, ensure_ascii=False))
    if not isinstance(resp, dict) or not isinstance(resp.get("selected"), list):
        return "heuristic"

    by_id = {c.cand_id: c for c in candidates}
    updated = 0
    for item in resp["selected"]:
        if not isinstance(item, dict) or "id" not in item:
            continue
        cid = int(item["id"])
        if cid in by_id:
            cand = by_id[cid]
            cand.score = round(float(item.get("score", cand.score)) + 10.0, 3)
            if item.get("title"):
                cand.title = str(item["title"]).strip()
            if item.get("reason"):
                cand.reason = f"LLM: {str(item['reason']).strip()}"
            updated += 1

    return "llm" if updated > 0 else "heuristic"


def _select_greedy_non_overlapping(candidates: Sequence[HighlightCandidate], count: int) -> List[HighlightCandidate]:
    """Жадно отбирает до count лучших непересекающихся кандидатов по убыванию оценки."""
    ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
    selected: List[HighlightCandidate] = []
    for cand in ranked:
        if len(selected) >= count:
            break
        overlaps = any(max(cand.start, s.start) < min(cand.end, s.end) - 0.15 for s in selected)
        if not overlaps:
            selected.append(cand)
    return selected


def run_highlights(args: argparse.Namespace) -> List[Path]:
    """Точка входа режима highlights."""
    video_path = Path(args.input).resolve()
    info = probe_media(video_path)
    if not info.has_video:
        raise MontageError(f"Во входном файле отсутствует видеопоток: {video_path}")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    aspect = "9:16" if args.vertical else args.aspect
    out_w, out_h = resolve_dimensions(aspect, args.height)
    fps = int(args.fps)
    keywords = [k.strip().lower() for k in re.split(r"[,;]+", args.keywords or "") if k.strip()]

    log_info(f"Режим HIGHLIGHTS: анализ {video_path.name} ({info.duration:.1f} с, выход {aspect} {out_w}x{out_h})...")
    tr_res = transcribe(video_path, language=args.language)
    if not tr_res.segments:
        raise MontageError("В видео не обнаружена речь для выделения лучших моментов.")

    log_info("Анализ профиля громкости и визуального движения...")
    audio_np = decode_mono_audio(video_path, sample_rate=16000)
    loud_t, loud_db, _ = compute_loudness_windows(audio_np, sample_rate=16000, window_ms=50.0, smooth_windows=3)
    loud_std = float(np.std(loud_db)) if loud_db.size else 1.0
    loud_z = (loud_db - float(np.mean(loud_db))) / max(1e-6, loud_std) if loud_db.size else np.zeros(0)

    vid_prof = analyze_video_profile(video_path, sample_fps=2.0)
    mot_std = float(np.std(vid_prof.motion)) if vid_prof.motion.size else 1.0
    mot_z = (vid_prof.motion - float(np.mean(vid_prof.motion))) / max(1e-6, mot_std)

    candidates = _build_candidates(
        segments=tr_res.segments,
        all_words=tr_res.words,
        min_len=args.min_len,
        max_len=args.max_len,
        loud_times=loud_t,
        loud_z=loud_z,
        vid_prof=vid_prof,
        mot_z=mot_z,
        keywords=keywords,
    )
    log_info(f"Сформировано кандидатов из целых фраз: {len(candidates)}.")

    scoring_method = _rerank_with_llm(candidates, args.count, keywords)
    selected = _select_greedy_non_overlapping(candidates, args.count)
    if not selected:
        raise MontageError("Не удалось отобрать подходящие фрагменты по заданным ограничениям длины.")

    log_info(f"Отобрано лучших непересекающихся клипов: {len(selected)} (метод: {scoring_method}).")

    exported_paths: List[Path] = []
    exported_words_per_clip: List[List[WordTiming]] = []
    summary_items: List[Dict[str, Any]] = []

    with TempWorkDir(prefix="aimontage_highlights_") as work_dir:
        for idx, cand in enumerate(selected, start=1):
            clip_dur = max(0.5, cand.end - cand.start)
            clip_out = out_dir / f"highlight_{idx:02d}.mp4"

            face_pos = None
            framing_mode = "fill"
            if aspect == "9:16":
                log_info(f"[{idx}/{len(selected)}] Поиск лица (Haar cascade) на {_fmt_mmss(cand.start)}–{_fmt_mmss(cand.end)}...")
                face_pos = detect_face_center(video_path, cand.start, cand.end)
                if face_pos is not None:
                    framing_mode = "face_crop"
                    log_info(f"  -> лицо найдено (медиана x={face_pos[0]:.2f}, y={face_pos[1]:.2f}), кадрирование 9:16 по лицу.")
                else:
                    framing_mode = "blurred_background"
                    log_info("  -> лицо не обнаружено, кадр вписывается с размытым фоном.")

            raw_clip = work_dir / f"raw_hl_{idx:02d}.mp4"
            normalize_video_clip(
                info=info,
                out_path=raw_clip,
                start=cand.start,
                duration=clip_dur,
                out_w=out_w,
                out_h=out_h,
                fps=fps,
                work_dir=work_dir,
                fit="fit" if framing_mode == "blurred_background" else "fill",
                face_center=face_pos,
            )

            clip_words = shift_words(tr_res.words, offset=-cand.start, clip_start=cand.start, clip_end=cand.end)
            exported_words_per_clip.append(clip_words)

            srt_path = write_srt(clip_words, clip_out.with_suffix(".srt"), style="shorts" if args.captions else "classic")
            ass_path: Optional[Path] = None
            if args.captions and clip_words:
                ass_path = write_ass(clip_words, work_dir / f"hl_{idx:02d}.ass", out_w, out_h, style="shorts")

            log_info(f"[{idx}/{len(selected)}] Экспорт {clip_out.name} («{cand.title}», {clip_dur:.1f} с)...")
            final_clip_info = finalize_video(
                assembled_video=raw_clip,
                output_path=clip_out,
                out_w=out_w,
                out_h=out_h,
                fps=fps,
                work_dir=work_dir,
                hook_text=cand.title,
                ass_path=ass_path,
            )
            exported_paths.append(clip_out)

            clip_report = {
                "mode": "highlights_clip",
                "rank": idx,
                "source_video": str(video_path),
                "output": str(clip_out),
                "srt": str(srt_path),
                "start_sec": cand.start,
                "end_sec": cand.end,
                "timecode": f"{_fmt_mmss(cand.start)} - {_fmt_mmss(cand.end)}",
                "duration_sec": round(final_clip_info.duration, 3),
                "title": cand.title,
                "score": cand.score,
                "scoring_method": scoring_method,
                "reason": cand.reason,
                "framing": framing_mode,
                "face_center": list(face_pos) if face_pos else None,
                "captions_burned": bool(args.captions),
                "features": cand.features,
                "text": cand.text,
            }
            save_json_report(clip_out, clip_report)
            summary_items.append(clip_report)

        reel_path: Optional[Path] = None
        if args.reel and exported_paths:
            reel_path = out_dir / "highlights_reel.mp4"
            log_info(f"Сборка общего шоурила (--reel) из {len(exported_paths)} клипов...")
            joined_reel = work_dir / "reel_joined.mp4"
            _, eff_tr, starts, tr_list = concat_with_transitions(
                clip_paths=exported_paths,
                out_path=joined_reel,
                fps=fps,
                work_dir=work_dir,
                transition=args.transition,
                requested_tr_dur=0.45,
            )
            reel_info = finalize_video(
                assembled_video=joined_reel,
                output_path=reel_path,
                out_w=out_w,
                out_h=out_h,
                fps=fps,
                work_dir=work_dir,
            )
            reel_words: List[WordTiming] = []
            for cw, st in zip(exported_words_per_clip, starts):
                reel_words.extend(shift_words(cw, offset=st))
            reel_srt = write_srt(reel_words, reel_path.with_suffix(".srt"), style="shorts")
            save_json_report(
                reel_path,
                {
                    "mode": "highlights_reel",
                    "output": str(reel_path),
                    "srt": str(reel_srt),
                    "duration_sec": round(reel_info.duration, 3),
                    "clips_count": len(exported_paths),
                    "transition_duration_sec": round(eff_tr, 4),
                    "transitions": tr_list,
                    "clips": [str(p) for p in exported_paths],
                },
            )
            exported_paths.append(reel_path)

    # Сохраняем сводные highlights.json и highlights.md
    hl_json_path = out_dir / "highlights.json"
    hl_md_path = out_dir / "highlights.md"

    hl_payload = {
        "source": str(video_path),
        "language": tr_res.language,
        "scoring_method": scoring_method,
        "reel": str(reel_path) if reel_path else None,
        "highlights": summary_items,
    }
    hl_json_path.write_text(json.dumps(hl_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Лучшие моменты: {video_path.name}",
        "",
        f"- **Источник:** `{video_path.name}` ({_fmt_mmss(info.duration)})",
        f"- **Метод отбора:** `{scoring_method}`",
        f"- **Формат:** `{aspect}` (`{out_w}x{out_h}`)",
        "",
        "## Отобранные клипы",
        "",
    ]
    for item in summary_items:
        md_lines.extend(
            [
                f"### {item['rank']}. {item['title']}",
                f"- **Таймкод:** `{item['timecode']}` ({item['start_sec']:.2f}s – {item['end_sec']:.2f}s)",
                f"- **Оценка:** `{item['score']:.2f}`",
                f"- **Причина выбора:** {item['reason']}",
                f"- **Кадрирование:** `{item['framing']}`",
                f"- **Файл:** `{Path(item['output']).name}`",
                f"- **Цитата:** > {item['text']}",
                "",
            ]
        )
    hl_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    log_info(f"Готово! Сохранены {hl_json_path.name}, {hl_md_path.name} и {len(exported_paths)} видео в {out_dir}")
    return exported_paths
