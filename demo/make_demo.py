#!/usr/bin/env python3
"""Демонстрационный и проверочный скрипт: генерирует тестовые медиа и прогоняет все 4 режима AI Montage."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aimontage.speech import (  # noqa: E402
    TranscriptResult,
    TranscriptSegment,
    compute_file_sha256,
    decode_mono_audio,
    save_transcription_cache,
    tts,
)
from aimontage.utils import (  # noqa: E402
    WordTiming,
    ensure_ffmpeg,
    log_info,
    log_warn,
    probe_media,
    run_ffmpeg,
)


def create_synth_beat(wav_path: Path, bpm: float = 120.0, duration: float = 18.0, lead_in: float = 0.25) -> Path:
    """Синтезирует чёткий ударный бит (бочка + хай-хэт) с заданным BPM для проверки --beat-sync."""
    sr = 44100
    total_samples = int(round(sr * duration))
    track = np.zeros(total_samples, dtype=np.float64)
    period = 60.0 / bpm
    rng = np.random.default_rng(12345)

    beat_idx = 0
    t_beat = lead_in
    while t_beat < duration - 0.15:
        start_i = int(round(t_beat * sr))
        # Удар бочки (чирп 130 -> 48 Гц с экспоненциальным затуханием)
        kick_len = min(int(0.18 * sr), total_samples - start_i)
        if kick_len > 0:
            tk = np.arange(kick_len, dtype=np.float64) / sr
            phase = 2.0 * math.pi * (48.0 * tk + 82.0 * (1.0 - np.exp(-tk * 28.0)) / 28.0)
            kick = 0.80 * np.sin(phase) * np.exp(-tk * 18.0)
            track[start_i : start_i + kick_len] += kick

        # На чётных долях добавляем короткий шумовой щелчок малого барабана / хай-хэта
        if beat_idx % 2 == 1:
            sn_len = min(int(0.09 * sr), total_samples - start_i)
            if sn_len > 0:
                ts = np.arange(sn_len, dtype=np.float64) / sr
                snare = 0.35 * rng.standard_normal(sn_len) * np.exp(-ts * 38.0)
                track[start_i : start_i + sn_len] += snare

        t_beat += period
        beat_idx += 1

    pcm = np.clip(track * 30000.0, -32768, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return wav_path


def create_test_clips(assets_dir: Path) -> List[Path]:
    """Создаёт набор тестовых видео (testsrc2, mandelbrot без звука, телефонное rotation=90) и фото."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Клип testsrc2: первые 1,8 с затемнены, далее яркое движение (тест для --smart)
    clip1 = assets_dir / "01_testsrc2_smart.mp4"
    fc1 = (
        "testsrc2=s=640x360:d=5.5:r=30,"
        "eq=brightness='if(lt(t,1.8),-0.75,0.0)':enable='lt(t,1.8)',format=yuv420p[v];"
        "sine=frequency=330:duration=5.5,volume=0.18[a]"
    )
    run_ffmpeg(
        [],
        ["-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip1)],
        filter_complex=fc1,
        work_dir=assets_dir,
        desc="генерация testsrc2",
    )

    # 2. Клип mandelbrot БЕЗ звуковой дорожки (тест автоподстановки anullsrc)
    clip2 = assets_dir / "02_mandelbrot_silent.mp4"
    fc2 = "mandelbrot=s=640x360:r=30,trim=0:5.0,setpts=PTS-STARTPTS,format=yuv420p[v]"
    run_ffmpeg(
        [],
        ["-map", "[v]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip2)],
        filter_complex=fc2,
        work_dir=assets_dir,
        desc="генерация mandelbrot",
    )

    # 3. Клип с телефонным поворотом rotation=90 в side_data
    raw_rot = assets_dir / "_raw_rot.mp4"
    clip3 = assets_dir / "03_phone_rotated.mp4"
    fc3 = "testsrc2=s=640x360:d=4.5:r=30,format=yuv420p[v];sine=frequency=440:duration=4.5,volume=0.15[a]"
    run_ffmpeg(
        [],
        ["-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(raw_rot)],
        filter_complex=fc3,
        work_dir=assets_dir,
        desc="генерация исходника для поворота",
    )
    ffmpeg_bin, _ = ensure_ffmpeg()
    subprocess.run(
        [ffmpeg_bin, "-y", "-display_rotation", "90", "-i", str(raw_rot), "-c", "copy", str(clip3)],
        capture_output=True,
        check=True,
    )
    raw_rot.unlink(missing_ok=True)

    # 4. Тестовое фото для Ken Burns
    photo1 = assets_dir / "04_sample_photo.png"
    img = Image.new("RGB", (960, 540), (24, 38, 78))
    drw = ImageDraw.Draw(img)
    drw.rectangle((80, 70, 880, 470), outline=(250, 204, 21), width=8)
    drw.ellipse((330, 120, 630, 420), fill=(59, 130, 246), outline=(255, 255, 255), width=5)
    img.save(photo1)

    return [clip1, clip2, clip3, photo1]


def create_tts_lecture(assets_dir: Path) -> Path:
    """
    Создаёт TTS-«лекцию» с длинными паузами и словами-паразитами («эээ», «хм», «эм»)
    для тестирования режимов highlights и clean.
    """
    phrases = [
        "Всем привет! Знаете ли вы главный секрет динамичного видеомонтажа?!",
        "эээ хм сегодня мы разберём ключевые алгоритмы обработки звука и кадра.",
        "Первое важное правило — никогда не оставляйте длинные пустые паузы в речи!",
        "эм эээ зритель моментально теряет внимание, когда темп повествования падает.",
        "Используйте умный монтаж и автосубтитры, чтобы каждый ролик смотрелся на одном дыхании!",
    ]
    pause_durations = [0.95, 1.05, 0.90, 1.00, 0.45]

    sr = 24000
    audio_chunks: List[np.ndarray] = []
    segments: List[TranscriptSegment] = []
    all_words: List[WordTiming] = []
    cursor = 0.25
    audio_chunks.append(np.zeros(int(round(sr * cursor)), dtype=np.float32))

    for idx, (phrase, pause_after) in enumerate(zip(phrases, pause_durations)):
        part_mp3 = assets_dir / f"_lec_part_{idx}.mp3"
        try:
            tts_res = tts(phrase, part_mp3, retries=2, offline_fallback=False)
        except Exception:
            os.environ["AIMONTAGE_OFFLINE"] = "1"
            tts_res = tts(phrase, part_mp3, retries=1, offline_fallback=True)

        samples = decode_mono_audio(part_mp3, sample_rate=sr)
        part_mp3.unlink(missing_ok=True)
        part_dur = samples.size / sr

        seg_words: List[WordTiming] = []
        for w in tts_res.words:
            sw = WordTiming(
                word=w.word,
                start=round(cursor + w.start, 3),
                end=round(cursor + min(part_dur, w.end), 3),
            )
            seg_words.append(sw)
            all_words.append(sw)

        segments.append(
            TranscriptSegment(
                start=round(cursor, 3),
                end=round(cursor + part_dur, 3),
                text=phrase,
                words=seg_words,
            )
        )
        audio_chunks.append(samples)
        cursor += part_dur

        # Вставляем намеренную тихую паузу (> 0.4 с) для проверки режима clean
        audio_chunks.append(np.zeros(int(round(sr * pause_after)), dtype=np.float32))
        cursor += pause_after

    full_audio = np.concatenate(audio_chunks)
    wav_lecture = assets_dir / "_lecture_voice.wav"
    pcm = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_lecture), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    lecture_mp4 = assets_dir / "lecture.mp4"
    total_dur = full_audio.size / sr
    fc = (
        f"testsrc2=s=854x480:d={total_dur:.3f}:r=30,format=yuv420p[v];"
        f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a]"
    )
    run_ffmpeg(
        ["-i", str(wav_lecture)],
        [
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(lecture_mp4),
        ],
        filter_complex=fc,
        work_dir=assets_dir,
        desc="сборка видео лекции",
    )
    wav_lecture.unlink(missing_ok=True)

    # Если тестовая среда изолирована от интернета (HuggingFace недоступен), засеваем кэш Whisper точными таймингами
    if os.environ.get("AIMONTAGE_OFFLINE") == "1":
        fhash = compute_file_sha256(lecture_mp4)
        seeded = TranscriptResult(language="ru", segments=segments, words=all_words, cached=True, file_hash=fhash)
        cache_file = save_transcription_cache(fhash, seeded, model_size="base", language="ru")
        # Дополнительно сохраняем универсальный ключ для автоязыка
        save_transcription_cache(fhash, seeded, model_size="base", language=None)
        log_warn(f"Офлайн-среда: эталонные тайминги лекции сохранены в кэш ({cache_file.name}).")

    return lecture_mp4


def _verify_mp4(mp4_path: Path) -> dict:
    """Проверяет соответствие выходного видео единому стандарту (H.264 yuv420p, AAC 48kHz stereo, SRT, JSON)."""
    assert mp4_path.is_file(), f"Не найден выходной видеофайл: {mp4_path}"
    srt_path = mp4_path.with_suffix(".srt")
    rep_path = mp4_path.with_suffix(".report.json")
    assert srt_path.is_file(), f"Рядом с видео не найден .srt: {srt_path}"
    assert rep_path.is_file(), f"Рядом с видео не найден JSON-отчёт: {rep_path}"

    _, ffprobe_bin = ensure_ffmpeg()
    proc = subprocess.run(
        [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    streams = meta["streams"]
    v_st = next(s for s in streams if s["codec_type"] == "video")
    a_st = next(s for s in streams if s["codec_type"] == "audio")

    assert v_st["codec_name"] == "h264", f"Ожидался кодек h264, получен {v_st['codec_name']}"
    assert v_st["pix_fmt"] == "yuv420p", f"Ожидался yuv420p, получен {v_st['pix_fmt']}"
    assert a_st["codec_name"] == "aac", f"Ожидался кодек aac, получен {a_st['codec_name']}"
    assert int(a_st["sample_rate"]) == 48000, f"Ожидалось 48000 Гц, получено {a_st['sample_rate']}"
    assert int(a_st["channels"]) == 2, f"Ожидалось 2 аудиоканала, получено {a_st['channels']}"
    return {
        "file": mp4_path.name,
        "resolution": f"{v_st['width']}x{v_st['height']}",
        "duration": round(float(meta["format"]["duration"]), 2),
    }


def _run_cli(cmd_args: List[str], env: dict) -> None:
    full_cmd = [sys.executable, str(ROOT_DIR / "montage.py"), *cmd_args]
    log_info("Запуск: python montage.py " + " ".join(cmd_args))
    subprocess.run(full_cmd, cwd=str(ROOT_DIR), env=env, check=True)


def main() -> int:
    work_root = ROOT_DIR / "demo" / "workspace"
    assets_dir = work_root / "assets"
    out_dir = work_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_info("=== 1. Генерация синтетических тестовых материалов ===")
    beat_wav = create_synth_beat(assets_dir / "beat_120bpm.wav", bpm=120.0, duration=18.0)
    clips = create_test_clips(assets_dir)
    lecture_mp4 = create_tts_lecture(assets_dir)

    env = os.environ.copy()
    summary = []

    log_info("=== 2. Проверка Режима 1: ASSEMBLE ===")
    asm_out = out_dir / "01_assembled.mp4"
    _run_cli(
        [
            "assemble",
            *[str(c) for c in clips],
            "-o",
            str(asm_out),
            "--music",
            str(beat_wav),
            "--beat-sync",
            "--smart",
            "--target",
            "11",
            "--title",
            "AI Montage: Автосклейка",
            "--outro",
            "Спасибо за просмотр!",
            "--transition",
            "random",
            "--aspect",
            "16:9",
            "--height",
            "720",
        ],
        env=env,
    )
    summary.append(("assemble", _verify_mp4(asm_out)))

    log_info("=== 3. Проверка Режима 2: HIGHLIGHTS ===")
    hl_dir = out_dir / "02_highlights"
    _run_cli(
        [
            "highlights",
            str(lecture_mp4),
            "-o",
            str(hl_dir),
            "--count",
            "2",
            "--min-len",
            "4",
            "--max-len",
            "15",
            "--vertical",
            "--captions",
            "--keywords",
            "секрет,правило",
            "--reel",
            "--height",
            "720",
        ],
        env=env,
    )
    assert (hl_dir / "highlights.json").is_file(), "Не создан highlights.json"
    assert (hl_dir / "highlights.md").is_file(), "Не создан highlights.md"
    summary.append(("highlights_clip", _verify_mp4(hl_dir / "highlight_01.mp4")))
    summary.append(("highlights_reel", _verify_mp4(hl_dir / "highlights_reel.mp4")))

    log_info("=== 4. Проверка Режима 3: CLEAN ===")
    clean_out = out_dir / "03_cleaned.mp4"
    _run_cli(
        [
            "clean",
            str(lecture_mp4),
            "-o",
            str(clean_out),
            "--min-silence",
            "0.4",
            "--pad",
            "0.10",
            "--remove-fillers",
            "--punch-in",
            "0.08",
            "--caption-style",
            "shorts",
            "--height",
            "720",
        ],
        env=env,
    )
    summary.append(("clean", _verify_mp4(clean_out)))

    log_info("=== 5. Проверка Режима 4: GENERATE ===")
    gen_out = out_dir / "04_generated" / "generated_topic.mp4"
    _run_cli(
        [
            "generate",
            "--topic",
            "Искусственный интеллект в видеомонтаже",
            "--scenes",
            "3",
            "--music",
            str(beat_wav),
            "--style",
            "shorts",
            "--aspect",
            "9:16",
            "--height",
            "720",
            "-o",
            str(gen_out),
        ],
        env=env,
    )
    assert (gen_out.parent / "script.json").is_file(), "Не создан script.json"
    summary.append(("generate", _verify_mp4(gen_out)))

    log_info("=== ВСЕ 4 РЕЖИМА УСПЕШНО ПРОШЛИ ПРОВЕРКУ! ===")
    for mode_name, meta in summary:
        log_info(f"  [{mode_name:15s}] {meta['file']} | {meta['resolution']} | {meta['duration']:.2f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
