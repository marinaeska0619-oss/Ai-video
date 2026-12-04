"""Режим 4 (generate): генеративный видеоролик по теме или текстовому сценарию с TTS и процедурным фоном."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .llm import PROMPT_3_SCRIPT_GEN, chat_json, is_llm_configured
from .speech import detect_text_language, tts
from .utils import (
    IMAGE_EXTENSIONS,
    MontageError,
    TempWorkDir,
    WordTiming,
    concat_with_transitions,
    finalize_video,
    find_font_bold,
    log_info,
    log_warn,
    render_photo_ken_burns,
    resolve_dimensions,
    save_json_report,
    shift_words,
    word_timings_to_dicts,
    write_ass,
    write_srt,
)

KEN_BURNS_CYCLE = ("zoom_in", "zoom_out", "pan_right", "pan_left")

# Уникальные цветовые палитры для процедурных фонов сцен: (верх_RGB, низ_RGB, пятна_RGB_список, акцент_RGB)
SCENE_PALETTES: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], List[Tuple[int, int, int]], Tuple[int, int, int]]] = [
    ((15, 23, 58), (48, 16, 74), [(236, 72, 153), (59, 130, 246), (139, 92, 246)], (250, 204, 21)),
    ((10, 42, 46), (16, 24, 52), [(16, 185, 129), (6, 182, 212), (52, 211, 153)], (167, 243, 208)),
    ((54, 20, 28), (24, 18, 44), [(249, 115, 22), (239, 68, 68), (245, 158, 11)], (254, 215, 170)),
    ((18, 28, 64), (12, 52, 78), [(56, 189, 248), (99, 102, 241), (14, 165, 233)], (186, 230, 253)),
    ((38, 18, 62), (18, 22, 38), [(168, 85, 247), (244, 63, 94), (217, 70, 239)], (253, 224, 71)),
    ((22, 34, 30), (36, 26, 20), [(132, 204, 22), (20, 184, 166), (234, 179, 8)], (217, 249, 157)),
]


@dataclass
class SceneSpec:
    """Описание одной сцены сценария."""

    index: int
    title: str
    text: str


def _parse_script_file(script_path: Path) -> Tuple[str, List[SceneSpec]]:
    """Разбирает текстовый файл сценария, где сцены разделены пустой строкой."""
    if not script_path.is_file():
        raise MontageError(f"Файл сценария не найден: {script_path}")

    raw = script_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise MontageError(f"Файл сценария пуст: {script_path}")

    blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw) if b.strip()]
    scenes: List[SceneSpec] = []
    doc_title = script_path.stem.replace("_", " ").strip().capitalize()

    for idx, block in enumerate(blocks, start=1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if len(lines) >= 2 and (lines[0].startswith("#") or len(lines[0]) <= 55):
            s_title = re.sub(r"^#+\s*", "", lines[0]).strip()
            s_text = " ".join(lines[1:]).strip()
            if idx == 1 and lines[0].startswith("# "):
                doc_title = s_title
        else:
            s_text = " ".join(lines)
            words = re.sub(r"[^\w\s-]", "", s_text).split()
            s_title = " ".join(words[:4]).capitalize() or f"Сцена {idx}"

        scenes.append(SceneSpec(index=idx, title=s_title, text=s_text))

    if not scenes:
        raise MontageError("Не удалось выделить ни одной сцены из файла сценария.")
    return doc_title, scenes


def _build_template_script(topic: str, n_scenes: int) -> Tuple[str, List[SceneSpec]]:
    """Шаблонный фолбэк генерации сценария, когда LLM не настроен или недоступен."""
    lang = detect_text_language(topic)
    count = max(1, n_scenes)

    if lang == "en":
        templates = [
            ("Why It Matters", f"Have you ever wondered how {topic} is changing our world right now? Let's break it down clearly!"),
            ("Core Principle", f"At its heart, {topic} combines smart automation with practical efficiency that saves hours of manual effort."),
            ("Key Advantage", f"The biggest secret behind {topic} is consistency: small improvements compound into dramatic results."),
            ("Common Mistake", f"Most beginners overlook structure when starting with {topic}, yet clear steps make all the difference."),
            ("Real-World Impact", f"Today, professionals apply {topic} every day to create sharper, faster, and more engaging outcomes."),
            ("What Comes Next", f"Start experimenting with {topic} today — even one practical step puts you ahead of the curve!"),
        ]
        video_title = topic.strip().title()
    else:
        templates = [
            ("Почему это важно?", f"Задумывались ли вы, почему тема «{topic}» сегодня меняет правила игры? Давайте разберёмся за минуту!"),
            ("Главная суть", f"В основе направления «{topic}» лежит простое правило: точные алгоритмы экономят часы рутинной работы."),
            ("Ключевое преимущество", f"Главный секрет эффективности в теме «{topic}» — системный подход, который даёт предсказуемый и яркий результат."),
            ("Частая ошибка", f"Многие упускают базовую структуру при знакомстве с темой «{topic}», хотя именно детали решают всё."),
            ("Практическая польза", f"Уже сегодня методы «{topic}» применяются на практике и помогают создавать качественный продукт быстрее."),
            ("Итог и первый шаг", f"Попробуйте применить идеи «{topic}» в своём проекте уже сегодня — результат вас приятно удивит!"),
        ]
        video_title = topic.strip()[:1].upper() + topic.strip()[1:]

    scenes: List[SceneSpec] = []
    for i in range(count):
        t_title, t_text = templates[i % len(templates)]
        if i >= len(templates):
            t_title = f"{t_title} ({i + 1})"
        scenes.append(SceneSpec(index=i + 1, title=t_title, text=t_text))
    return video_title, scenes


def _generate_script(topic: Optional[str], script_file: Optional[str], n_scenes: int) -> Tuple[str, List[SceneSpec], str]:
    """Возвращает (название_ролика, список_сцен, источник_сценария)."""
    if script_file:
        title, scenes = _parse_script_file(Path(script_file))
        return title, scenes, "script_file"

    clean_topic = (topic or "").strip()
    if not clean_topic:
        raise MontageError("Для режима generate укажите --topic «тема» или --script файл.txt.")

    if is_llm_configured():
        user_msg = json.dumps({"topic": clean_topic, "scenes_count": max(1, n_scenes)}, ensure_ascii=False)
        resp = chat_json(PROMPT_3_SCRIPT_GEN, user_msg, temperature=0.6)
        if isinstance(resp, dict) and isinstance(resp.get("scenes"), list) and resp["scenes"]:
            v_title = str(resp.get("title") or clean_topic).strip()
            parsed_scenes: List[SceneSpec] = []
            for idx, item in enumerate(resp["scenes"][: max(1, n_scenes)], start=1):
                if isinstance(item, dict) and item.get("text"):
                    parsed_scenes.append(
                        SceneSpec(
                            index=idx,
                            title=str(item.get("title") or f"Сцена {idx}").strip(),
                            text=str(item["text"]).strip(),
                        )
                    )
            if parsed_scenes:
                return v_title, parsed_scenes, "llm"

    log_warn(
        "LLM не настроен (нет OPENAI_API_KEY) или недоступен — "
        "используется шаблонный генератор сценария."
    )
    v_title, scenes = _build_template_script(clean_topic, n_scenes)
    return v_title, scenes, "template_fallback"


def _render_procedural_scene_image(
    out_img_path: Path,
    width: int,
    height: int,
    scene_idx: int,
    scene_title: str,
) -> Path:
    """
    Генерирует процедурный фон через Pillow:
    плавный градиент, размытые цветовые пятна, индивидуальная палитра сцены и заголовок сцены.
    """
    c_top, c_bot, blobs, accent = SCENE_PALETTES[(scene_idx - 1) % len(SCENE_PALETTES)]

    # Векторизованный диагонально-вертикальный градиент
    y_lin = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_lin = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    mix = np.clip(0.72 * y_lin + 0.28 * x_lin, 0.0, 1.0)[..., None]

    top_arr = np.array(c_top, dtype=np.float32)
    bot_arr = np.array(c_bot, dtype=np.float32)
    grad = np.clip(top_arr * (1.0 - mix) + bot_arr * mix, 0, 255).astype(np.uint8)
    base_img = Image.fromarray(grad, mode="RGB").convert("RGBA")

    # Рисуем мягкие цветовые пятна в уменьшенном буфере для быстрого размытия и низкого потребления RAM
    scale_div = 4
    sw, sh = max(64, width // scale_div), max(64, height // scale_div)
    blob_layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(blob_layer)

    rng = np.random.default_rng(1007 * scene_idx + 42)
    for b_idx in range(5):
        color = blobs[b_idx % len(blobs)]
        cx = int(rng.uniform(0.12 * sw, 0.88 * sw))
        cy = int(rng.uniform(0.15 * sh, 0.85 * sh))
        rx = int(rng.uniform(0.18 * sw, 0.40 * sw))
        ry = int(rng.uniform(0.18 * sh, 0.40 * sh))
        alpha = int(rng.integers(95, 155))
        b_draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(color[0], color[1], color[2], alpha))

    blur_radius = max(12, min(sw, sh) // 5)
    blob_layer = blob_layer.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    blob_full = blob_layer.resize((width, height), resample=Image.Resampling.BICUBIC)
    composed = Image.alpha_composite(base_img, blob_full)

    # Тонкая декоративная плашка и заголовок сцены в верхней трети кадра
    draw = ImageDraw.Draw(composed)
    font_path, _ = find_font_bold()
    title_size = max(24, int(round(min(width, height) * 0.048)))
    badge_size = max(16, int(round(title_size * 0.56)))
    font_title = ImageFont.truetype(font_path, title_size)
    font_badge = ImageFont.truetype(font_path, badge_size)

    # Перенос заголовка сцены по ширине кадра
    max_text_w = int(width * 0.80)
    words = scene_title.strip().split()
    lines: List[str] = []
    cur: List[str] = []
    for w in words:
        test_line = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test_line, font=font_title)
        if cur and (bbox[2] - bbox[0]) > max_text_w:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    title_multiline = "\n".join(lines[:3])

    top_y = int(height * 0.14)
    badge_label = f"СЦЕНА {scene_idx:02d}" if detect_text_language(scene_title) == "ru" else f"SCENE {scene_idx:02d}"
    b_box = draw.textbbox((0, 0), badge_label, font=font_badge)
    bw, bh = b_box[2] - b_box[0], b_box[3] - b_box[1]
    bx = (width - bw) // 2
    draw.rounded_rectangle(
        (bx - 18, top_y - 8, bx + bw + 18, top_y + bh + 10),
        radius=12,
        fill=(0, 0, 0, 125),
        outline=(accent[0], accent[1], accent[2], 210),
        width=2,
    )
    draw.text((bx, top_y), badge_label, font=font_badge, fill=(accent[0], accent[1], accent[2], 255))

    t_box = draw.multiline_textbbox((0, 0), title_multiline, font=font_title, spacing=8, align="center")
    tw = t_box[2] - t_box[0]
    tx = (width - tw) // 2
    ty = top_y + bh + 26
    # Мягкая тень под заголовком сцены
    draw.multiline_text((tx + 2, ty + 3), title_multiline, font=font_title, fill=(0, 0, 0, 185), spacing=8, align="center")
    draw.multiline_text((tx, ty), title_multiline, font=font_title, fill=(255, 255, 255, 250), spacing=8, align="center")

    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_img_path, format="PNG")
    return out_img_path


def _load_user_images(images_dir: Optional[str]) -> List[Path]:
    """Собирает пользовательские изображения из папки --images."""
    if not images_dir:
        return []
    p = Path(images_dir)
    if not p.is_dir():
        raise MontageError(f"Папка с изображениями не найдена: {p}")
    imgs = sorted(
        (f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda x: x.name.lower(),
    )
    if not imgs:
        log_warn(f"В папке {p} нет поддерживаемых изображений — будет использован процедурный фон.")
    return imgs


def run_generate(args: argparse.Namespace) -> Path:
    """Точка входа режима generate."""
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_w, out_h = resolve_dimensions(args.aspect, args.height)
    fps = int(args.fps)

    music_path: Optional[Path] = Path(args.music).resolve() if args.music else None
    if music_path is not None and not music_path.is_file():
        raise MontageError(f"Музыкальный файл не найден: {music_path}")

    user_images = _load_user_images(args.images)

    log_info(f"Режим GENERATE: подготовка сценария ({args.aspect}, {out_w}x{out_h}@{fps}fps)...")
    video_title, scenes, script_source = _generate_script(args.topic, args.script, args.scenes)
    log_info(f"Сценарий готов («{video_title}», сцен: {len(scenes)}, источник: {script_source}).")

    scene_records: List[Dict[str, Any]] = []
    scene_word_lists: List[List[WordTiming]] = []

    with TempWorkDir(prefix="aimontage_generate_") as work_dir:
        scene_clips: List[Path] = []

        for idx, sc in enumerate(scenes, start=1):
            log_info(f"[Сцена {idx}/{len(scenes)}] Озвучка TTS: «{sc.title}»...")
            tts_audio = work_dir / f"scene_{idx:03d}_tts.mp3"
            tts_res = tts(sc.text, tts_audio, voice=args.voice, retries=3)

            # Длительность сцены = длительность озвучки + 0,4 с
            scene_dur = round(max(0.8, tts_res.duration + 0.4), 3)

            if user_images:
                img_path = user_images[(idx - 1) % len(user_images)]
                visual_source = str(img_path)
            else:
                img_path = work_dir / f"scene_{idx:03d}_bg.png"
                _render_procedural_scene_image(img_path, out_w, out_h, idx, sc.title)
                visual_source = "procedural_pillow"

            kb_dir = KEN_BURNS_CYCLE[(idx - 1) % len(KEN_BURNS_CYCLE)]
            log_info(f"[Сцена {idx}/{len(scenes)}] Рендер видеоклипа ({kb_dir}, {scene_dur:.2f} с)...")
            clip_p = work_dir / f"scene_{idx:03d}_clip.mp4"
            render_photo_ken_burns(
                image_path=img_path,
                out_path=clip_p,
                duration=scene_dur,
                out_w=out_w,
                out_h=out_h,
                fps=fps,
                work_dir=work_dir,
                direction=kb_dir,
                audio_path=tts_audio,
            )
            scene_clips.append(clip_p)
            scene_word_lists.append(tts_res.words)
            scene_records.append(
                {
                    "index": sc.index,
                    "title": sc.title,
                    "text": sc.text,
                    "voice": tts_res.voice,
                    "tts_duration_sec": round(tts_res.duration, 3),
                    "clip_duration_sec": scene_dur,
                    "ken_burns": kb_dir,
                    "visual_source": visual_source,
                    "words_local": word_timings_to_dicts(tts_res.words),
                }
            )

        log_info(f"Склейка {len(scene_clips)} сцен с переходами ({args.transition})...")
        joined_scenes = work_dir / "scenes_joined.mp4"
        _, eff_tr, scene_starts, tr_list = concat_with_transitions(
            clip_paths=scene_clips,
            out_path=joined_scenes,
            fps=fps,
            work_dir=work_dir,
            transition=args.transition,
            requested_tr_dur=0.45,
        )

        # Сдвигаем пословные тайминги каждой сцены на её точное начало в склеенном таймлайне
        global_words: List[WordTiming] = []
        for s_idx, (w_list, st_offset) in enumerate(zip(scene_word_lists, scene_starts)):
            shifted = shift_words(w_list, offset=st_offset)
            global_words.extend(shifted)
            scene_records[s_idx]["timeline_start_sec"] = round(st_offset, 3)
            scene_records[s_idx]["timeline_end_sec"] = round(
                st_offset + scene_records[s_idx]["clip_duration_sec"], 3
            )
            scene_records[s_idx]["words_timeline"] = word_timings_to_dicts(shifted)

        srt_path = write_srt(global_words, out_path.with_suffix(".srt"), style=args.style)
        ass_path = write_ass(global_words, work_dir / "gen_subs.ass", out_w, out_h, style=args.style)

        log_info("Наложение субтитров, вступительного титра и сведение с фоновой музыкой...")
        final_info = finalize_video(
            assembled_video=joined_scenes,
            output_path=out_path,
            out_w=out_w,
            out_h=out_h,
            fps=fps,
            work_dir=work_dir,
            title_text=video_title,
            ass_path=ass_path,
            music_path=music_path,
            duck_music=True,
        )

    # Сохраняем script.json и JSON-отчёт о решениях рядом с видео
    script_json_path = out_path.parent / "script.json"
    script_payload = {
        "title": video_title,
        "topic": args.topic,
        "script_source": script_source,
        "output_video": str(out_path),
        "srt": str(srt_path),
        "duration_sec": round(final_info.duration, 3),
        "aspect": args.aspect,
        "resolution": f"{out_w}x{out_h}",
        "subtitle_style": args.style,
        "transition_duration_sec": round(eff_tr, 4),
        "transitions": tr_list,
        "scenes": scene_records,
    }
    script_json_path.write_text(json.dumps(script_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = save_json_report(out_path, {"mode": "generate", **script_payload})

    log_info(
        f"Готово! Видео: {out_path} ({final_info.duration:.2f} с), "
        f"сценарий: {script_json_path.name}, отчёт: {report_path.name}"
    )
    return out_path
