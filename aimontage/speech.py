"""Распознавание речи (faster-whisper с кэшем по SHA-256) и синтез речи (edge-tts с повторами)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import edge_tts
import numpy as np

from .analysis import compute_loudness_windows, decode_mono_audio
from .utils import MontageError, WordTiming, log_info, log_warn, probe_media

TICKS_PER_SECOND = 10_000_000.0

DEFAULT_VOICES: Dict[str, str] = {
    "ru": "ru-RU-DmitryNeural",
    "en": "en-US-GuyNeural",
    "de": "de-DE-ConradNeural",
    "es": "es-ES-AlvaroNeural",
    "fr": "fr-FR-HenriNeural",
}

_WHISPER_MODELS: Dict[str, Any] = {}


@dataclass
class TranscriptSegment:
    """Фраза (сегмент) распознанной речи с пословными таймингами."""

    start: float
    end: float
    text: str
    words: List[WordTiming]


@dataclass
class TranscriptResult:
    """Полный результат транскрибации медиафайла."""

    language: str
    segments: List[TranscriptSegment]
    words: List[WordTiming]
    cached: bool = False
    file_hash: str = ""


@dataclass
class TTSResult:
    """Результат синтеза речи для одной сцены."""

    audio_path: Path
    duration: float
    voice: str
    words: List[WordTiming]


def get_cache_dir() -> Path:
    """Возвращает директорию кэша результатов распознавания Whisper."""
    env_dir = os.environ.get("AIMONTAGE_CACHE_DIR", "").strip()
    base = Path(env_dir) if env_dir else (Path.home() / ".cache" / "aimontage" / "whisper")
    base.mkdir(parents=True, exist_ok=True)
    return base


def compute_file_sha256(file_path: Path) -> str:
    """Вычисляет SHA-256 хэш файла потоково блоками по 1 МБ."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def detect_text_language(text: str) -> str:
    """Автоматически определяет язык текста (ru / en) по соотношению кириллицы и латиницы."""
    cyr = len(re.findall(r"[а-яА-ЯёЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    return "ru" if cyr >= lat and cyr > 0 else ("en" if lat > 0 else "ru")


def select_voice_for_text(text: str, explicit_voice: Optional[str] = None) -> str:
    """Выбирает голос edge-tts явно или автоматически по языку текста."""
    if explicit_voice and explicit_voice.strip():
        return explicit_voice.strip()
    lang = detect_text_language(text)
    return DEFAULT_VOICES.get(lang, DEFAULT_VOICES["ru"])


def _normalize_word_stem(token: str) -> str:
    """Очищает токен до буквенно-цифровой основы в нижнем регистре для сопоставления слов."""
    return re.sub(r"[^\w]", "", token.lower().replace("ё", "е"))


def restore_punctuation(original_text: str, boundary_words: Sequence[WordTiming]) -> List[WordTiming]:
    """
    Восстанавливает знаки препинания, кавычки, тире и регистр из исходного текста
    по сырым словам из событий WordBoundary сервиса edge-tts.
    """
    if not boundary_words:
        return []

    raw_tokens = [tok for tok in original_text.strip().split() if tok]
    # Присоединяем одиночные тире («—», «-», «–») к предыдущему слову, чтобы они не терялись
    surface_tokens: List[str] = []
    for tok in raw_tokens:
        if tok in {"—", "–", "-"} and surface_tokens:
            surface_tokens[-1] = f"{surface_tokens[-1]} {tok}"
        elif not _normalize_word_stem(tok) and surface_tokens:
            surface_tokens[-1] = f"{surface_tokens[-1]}{tok}"
        else:
            surface_tokens.append(tok)

    if not surface_tokens:
        return list(boundary_words)

    restored: List[WordTiming] = []
    src_idx = 0
    n_src = len(surface_tokens)

    for bw in boundary_words:
        bw_stem = _normalize_word_stem(bw.word)
        matched_word = bw.word

        # Ищем совпадение в небольшом окне вперёд по исходному тексту
        for lookahead in range(min(4, n_src - src_idx)):
            cand = surface_tokens[src_idx + lookahead]
            cand_stem = _normalize_word_stem(cand)
            if not cand_stem:
                continue
            if cand_stem == bw_stem or bw_stem in cand_stem or cand_stem in bw_stem:
                # Если перед совпавшим словом остались пропущенные короткие частицы, приклеиваем их
                if lookahead > 0:
                    prefix = " ".join(surface_tokens[src_idx : src_idx + lookahead])
                    matched_word = f"{prefix} {cand}"
                else:
                    matched_word = cand
                src_idx = src_idx + lookahead + 1
                break

        restored.append(
            WordTiming(
                word=matched_word,
                start=round(bw.start, 3),
                end=round(max(bw.start + 0.05, bw.end), 3),
                probability=bw.probability,
            )
        )

    # Если в конце исходного текста остались нераспределённые знаки/слова — присоединяем к финальному слову
    if src_idx < n_src and restored:
        tail = " ".join(surface_tokens[src_idx:])
        restored[-1].word = f"{restored[-1].word} {tail}".strip()

    return restored


def _get_whisper_model(model_size: str) -> Any:
    """Лениво инициализирует модель faster-whisper в режиме CPU int8 (экономия памяти < 1 ГБ RAM)."""
    if model_size not in _WHISPER_MODELS:
        from faster_whisper import WhisperModel

        cpu_threads = min(4, max(1, os.cpu_count() or 2))
        log_info(f"Загрузка модели faster-whisper '{model_size}' (CPU int8)...")
        _WHISPER_MODELS[model_size] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
        )
    return _WHISPER_MODELS[model_size]


def save_transcription_cache(
    file_hash: str,
    result: TranscriptResult,
    model_size: str = "base",
    language: Optional[str] = None,
) -> Path:
    """Сохраняет результат транскрибации в JSON-кэш по SHA-256 хэшу файла."""
    cache_dir = get_cache_dir()
    key = f"{file_hash}_{model_size}_{language or 'auto'}.json"
    cache_path = cache_dir / key
    payload = {
        "language": result.language,
        "file_hash": file_hash,
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "words": [asdict(w) for w in seg.words],
            }
            for seg in result.segments
        ],
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache_path


def _load_transcription_cache(
    file_hash: str,
    model_size: str,
    language: Optional[str],
) -> Optional[TranscriptResult]:
    """Проверяет наличие закэшированной транскрибации по хэшу файла."""
    cache_dir = get_cache_dir()
    candidates = [
        cache_dir / f"{file_hash}_{model_size}_{language or 'auto'}.json",
        cache_dir / f"{file_hash}_seeded.json",
    ]
    for cpath in candidates:
        if cpath.is_file():
            try:
                data = json.loads(cpath.read_text(encoding="utf-8"))
                segments: List[TranscriptSegment] = []
                all_words: List[WordTiming] = []
                for s in data.get("segments", []):
                    s_words = [WordTiming(**w) for w in s.get("words", [])]
                    segments.append(
                        TranscriptSegment(
                            start=float(s["start"]),
                            end=float(s["end"]),
                            text=str(s["text"]),
                            words=s_words,
                        )
                    )
                    all_words.extend(s_words)
                return TranscriptResult(
                    language=str(data.get("language", language or "ru")),
                    segments=segments,
                    words=all_words,
                    cached=True,
                    file_hash=file_hash,
                )
            except Exception:
                continue
    return None


def _offline_energy_transcribe(audio_16k: np.ndarray, language: Optional[str]) -> TranscriptResult:
    """Резервная сегментация активной речи по огибающей энергии (только при AIMONTAGE_OFFLINE=1)."""
    times, db, thresh = compute_loudness_windows(audio_16k, sample_rate=16000, window_ms=20.0, smooth_windows=5)
    segments: List[TranscriptSegment] = []
    all_words: List[WordTiming] = []
    if times.size == 0:
        return TranscriptResult(language=language or "ru", segments=[], words=[], cached=False)

    active = db >= thresh
    in_seg = False
    seg_start = 0.0
    dt = 0.02
    idx = 1
    for i, flag in enumerate(active):
        t = float(times[i])
        if flag and not in_seg:
            seg_start = max(0.0, t - 0.5 * dt)
            in_seg = True
        elif not flag and in_seg:
            seg_end = t
            if seg_end - seg_start >= 0.18:
                n_w = max(1, int(round((seg_end - seg_start) / 0.38)))
                edges = np.linspace(seg_start, seg_end, n_w + 1)
                s_words = [
                    WordTiming(
                        word=f"фрагмент_{idx + k}{'.' if k == n_w - 1 else ''}",
                        start=round(float(edges[k]), 3),
                        end=round(float(edges[k + 1]), 3),
                    )
                    for k in range(n_w)
                ]
                idx += n_w
                segments.append(
                    TranscriptSegment(
                        start=round(seg_start, 3),
                        end=round(seg_end, 3),
                        text=" ".join(w.word for w in s_words),
                        words=s_words,
                    )
                )
                all_words.extend(s_words)
            in_seg = False
    return TranscriptResult(language=language or "ru", segments=segments, words=all_words, cached=False)


def transcribe(
    media_path: Path,
    language: Optional[str] = None,
    model_size: Optional[str] = None,
) -> TranscriptResult:
    """
    Транскрибирует аудио из видео/аудиофайла с таймингами слов через faster-whisper.
    Аудио декодируется через ffmpeg в numpy float32 mono 16 кГц (без использования PyAV).
    Результат кэшируется на диске по SHA-256 хэшу файла.
    """
    media_path = Path(media_path)
    if not media_path.is_file():
        raise MontageError(f"Файл для распознавания речи не найден: {media_path}")

    chosen_model = model_size or os.environ.get("WHISPER_MODEL", "base")
    file_hash = compute_file_sha256(media_path)

    cached = _load_transcription_cache(file_hash, chosen_model, language)
    if cached is not None:
        log_info(f"Транскрипция загружена из кэша ({media_path.name}, слов: {len(cached.words)}).")
        return cached

    log_info(f"Декодирование аудио 16 кГц mono float32 через FFmpeg: {media_path.name}...")
    audio_np = decode_mono_audio(media_path, sample_rate=16000)
    if audio_np.size < 800:
        log_warn(f"В файле {media_path.name} отсутствует звуковая дорожка или звук слишком короткий.")
        empty_res = TranscriptResult(language=language or "ru", segments=[], words=[], cached=False, file_hash=file_hash)
        save_transcription_cache(file_hash, empty_res, chosen_model, language)
        return empty_res

    try:
        model = _get_whisper_model(chosen_model)
        log_info("Распознавание речи (faster-whisper, пословные тайминги)...")
        seg_iter, info = model.transcribe(
            audio_np,
            language=language,
            word_timestamps=True,
            vad_filter=True,
            beam_size=3,
        )
        segments: List[TranscriptSegment] = []
        all_words: List[WordTiming] = []
        for seg in seg_iter:
            seg_words: List[WordTiming] = []
            for w in seg.words or []:
                token = (w.word or "").strip()
                if not token:
                    continue
                wt = WordTiming(
                    word=token,
                    start=round(float(w.start), 3),
                    end=round(max(float(w.start) + 0.04, float(w.end)), 3),
                    probability=round(float(getattr(w, "probability", 1.0)), 3),
                )
                seg_words.append(wt)
                all_words.append(wt)

            seg_text = (seg.text or "").strip()
            if seg_text:
                segments.append(
                    TranscriptSegment(
                        start=round(float(seg.start), 3),
                        end=round(float(seg.end), 3),
                        text=seg_text,
                        words=seg_words,
                    )
                )
        detected_lang = getattr(info, "language", None) or language or "ru"
        result = TranscriptResult(
            language=detected_lang,
            segments=segments,
            words=all_words,
            cached=False,
            file_hash=file_hash,
        )
    except Exception as exc:
        if os.environ.get("AIMONTAGE_OFFLINE") == "1":
            log_warn(f"Модель Whisper недоступна офлайн ({exc}); используется энерго-сегментация.")
            result = _offline_energy_transcribe(audio_np, language)
            result.file_hash = file_hash
        else:
            raise MontageError(f"Ошибка распознавания речи faster-whisper: {exc}") from exc

    save_transcription_cache(file_hash, result, chosen_model, language)
    log_info(f"Распознано фраз: {len(result.segments)}, слов: {len(result.words)} (язык: {result.language}).")
    return result


async def _edge_tts_stream_once(text: str, voice: str, out_audio_path: Path) -> List[WordTiming]:
    """Выполняет одну попытку потокового синтеза речи через edge-tts с WordBoundary."""
    communicate = edge_tts.Communicate(text=text, voice=voice, boundary="WordBoundary")
    audio_chunks: List[bytes] = []
    raw_words: List[WordTiming] = []

    async for event in communicate.stream():
        ev_type = event.get("type")
        if ev_type == "audio":
            data = event.get("data")
            if data:
                audio_chunks.append(data)
        elif ev_type == "WordBoundary":
            offset_sec = float(event.get("offset", 0)) / TICKS_PER_SECOND
            dur_sec = max(0.05, float(event.get("duration", 0)) / TICKS_PER_SECOND)
            w_text = str(event.get("text", "")).strip()
            if w_text:
                raw_words.append(
                    WordTiming(
                        word=w_text,
                        start=offset_sec,
                        end=offset_sec + dur_sec,
                    )
                )

    if not audio_chunks:
        raise RuntimeError("Сервис edge-tts не вернул аудиоданных.")

    out_audio_path.parent.mkdir(parents=True, exist_ok=True)
    out_audio_path.write_bytes(b"".join(audio_chunks))
    return raw_words


def _synthesize_offline_speech(text: str, out_audio_path: Path, voice: str) -> TTSResult:
    """Формантный офлайн-синтез с точными таймингами слов и паузами (при AIMONTAGE_OFFLINE=1)."""
    sr = 24000
    tokens = [t for t in text.strip().split() if t]
    if not tokens:
        tokens = ["Пауза."]

    words: List[WordTiming] = []
    audio_parts: List[np.ndarray] = []
    cursor = 0.08
    audio_parts.append(np.zeros(int(sr * cursor), dtype=np.float32))

    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    for tok in tokens:
        clean = _normalize_word_stem(tok)
        dur = max(0.18, min(0.75, 0.12 + 0.052 * max(1, len(clean))))
        n_samp = int(round(sr * dur))
        t = np.arange(n_samp, dtype=np.float64) / sr
        f0 = float(rng.uniform(125.0, 165.0))
        # Голосовые гармоники с мягкой огибающей слогов
        syllables = max(1, len(re.findall(r"[аеёиоуыэюяaeiouy]", clean)) or 1)
        env = np.sin(math.pi * t / dur) ** 0.45 * (0.72 + 0.28 * np.sin(2.0 * math.pi * syllables * t / dur) ** 2)
        wave_sig = (
            0.55 * np.sin(2.0 * math.pi * f0 * t)
            + 0.28 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
            + 0.14 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
        ) * env * 0.35

        audio_parts.append(wave_sig.astype(np.float32))
        words.append(WordTiming(word=tok, start=round(cursor, 3), end=round(cursor + dur, 3)))
        cursor += dur

        # Естественная межсловная или межфразовая пауза
        gap = 0.24 if re.search(r"[.!?…]$", tok) else (0.12 if re.search(r"[,;:—]$", tok) else 0.05)
        audio_parts.append(np.zeros(int(round(sr * gap)), dtype=np.float32))
        cursor += gap

    full_wave = np.concatenate(audio_parts)
    pcm16 = np.clip(full_wave * 32767.0, -32768, 32767).astype(np.int16)

    wav_tmp = out_audio_path if out_audio_path.suffix.lower() == ".wav" else out_audio_path.with_suffix(".wav")
    out_audio_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    if wav_tmp != out_audio_path:
        from .utils import run_ffmpeg

        run_ffmpeg(["-i", str(wav_tmp)], ["-c:a", "libmp3lame", "-q:a", "3", str(out_audio_path)], desc="кодирование TTS")
        wav_tmp.unlink(missing_ok=True)

    info = probe_media(out_audio_path)
    return TTSResult(audio_path=out_audio_path, duration=info.duration, voice=voice, words=words)


def tts(
    text: str,
    out_audio_path: Path,
    voice: Optional[str] = None,
    retries: int = 3,
    offline_fallback: bool = False,
) -> TTSResult:
    """
    Синтезирует речь через edge-tts (boundary="WordBoundary") с 3 повторами при сетевых сбоях
    и восстанавливает знаки препинания из исходного текста.
    """
    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        raise MontageError("Передан пустой текст для синтеза речи.")

    chosen_voice = select_voice_for_text(clean_text, voice)
    out_audio_path = Path(out_audio_path)
    last_err: Optional[Exception] = None

    for attempt in range(1, max(1, retries) + 1):
        try:
            raw_words = asyncio.run(_edge_tts_stream_once(clean_text, chosen_voice, out_audio_path))
            info = probe_media(out_audio_path)
            if not raw_words:
                # Если сервис вернул аудио без метаданных слов — равномерно распределяем токены
                tokens = clean_text.split()
                step = max(0.1, info.duration / max(1, len(tokens)))
                raw_words = [
                    WordTiming(word=tok, start=i * step, end=(i + 1) * step)
                    for i, tok in enumerate(tokens)
                ]
            else:
                raw_words = restore_punctuation(clean_text, raw_words)

            return TTSResult(
                audio_path=out_audio_path,
                duration=info.duration,
                voice=chosen_voice,
                words=raw_words,
            )
        except Exception as exc:
            last_err = exc
            log_warn(f"Сбой сети при синтезе речи edge-tts (попытка {attempt}/{retries}): {exc}")
            if attempt < retries:
                time.sleep(min(3.0, 0.8 * attempt))

    if offline_fallback or os.environ.get("AIMONTAGE_OFFLINE") == "1":
        log_warn("Нет сети для edge-tts после 3 попыток — используется локальный резервный синтезатор.")
        return _synthesize_offline_speech(clean_text, out_audio_path, chosen_voice)

    raise MontageError(
        f"Не удалось синтезировать речь через edge-tts после {retries} попыток. "
        f"Проверьте подключение к интернету. Последняя ошибка: {last_err}"
    )
