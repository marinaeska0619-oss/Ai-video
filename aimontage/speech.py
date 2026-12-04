"""Распознавание речи (faster-whisper с кэшем по SHA-256) и синтез речи (edge-tts с повторами)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import ssl
import subprocess
import time
import urllib.parse
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import edge_tts
import numpy as np

from .analysis import compute_loudness_windows, decode_mono_audio
from .utils import MontageError, TempWorkDir, WordTiming, log_info, log_warn, probe_media, run_ffmpeg

TICKS_PER_SECOND = 10_000_000.0
_PREFERRED_SSL_MODE = 0
_EDGE_TTS_UNREACHABLE = False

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


def _detect_tts_proxy() -> Optional[str]:
    """Определяет HTTP-прокси из aimontage.env, переменных окружения или системных настроек Windows."""
    from .llm import _load_local_env

    _load_local_env()
    for env_key in ("AIMONTAGE_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env_key, "").strip()
        if val and val.lower().startswith(("http://", "https://")):
            return val

    try:
        sys_proxies = urllib.request.getproxies()
        raw = (sys_proxies.get("http") or sys_proxies.get("https") or "").strip()
        if raw:
            if not raw.lower().startswith(("http://", "https://", "socks")):
                raw = f"http://{raw}"
            # Локальные прокси Windows (127.0.0.1 / localhost) принимают CONNECT по http://, а не https://
            if raw.lower().startswith("https://127.0.0.1") or raw.lower().startswith("https://localhost"):
                raw = "http://" + raw[len("https://") :]
            if raw.lower().startswith(("http://", "https://")):
                return raw
    except Exception:
        pass
    return None


def _build_ssl_context(mode: int) -> ssl.SSLContext:
    """
    Создаёт SSLContext с защитой от ошибок DPI / антивирусов / TLS 1.3 middlebox:
    - mode 0: системные сертификаты ОС + certifi + OP_NO_TICKET;
    - mode 1: принудительный TLS 1.2 + OP_NO_TICKET (устраняет [SSL: INVALID_SESSION_ID] в OpenSSL 3);
    - mode 2: принудительный TLS 1.2 без строгой проверки подменённого провайдером/антивирусом сертификата.
    """
    ca_file: Optional[str] = None
    try:
        import certifi

        ca_file = certifi.where()
    except Exception:
        ca_file = None

    if mode in (0, 1):
        ctx = ssl.create_default_context()
        if ca_file and os.path.isfile(ca_file):
            try:
                ctx.load_verify_locations(cafile=ca_file)
            except Exception:
                pass
    else:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    ctx.options |= getattr(ssl, "OP_NO_TICKET", 0)
    if mode in (1, 2):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        if hasattr(ssl, "OP_ENABLE_MIDDLEBOX_COMPAT"):
            ctx.options &= ~ssl.OP_ENABLE_MIDDLEBOX_COMPAT
        try:
            ctx.set_ciphers("DEFAULT:@SECLEVEL=1")
        except ssl.SSLError:
            pass
    return ctx


def _apply_edge_ssl_context(ctx: ssl.SSLContext) -> None:
    """Устанавливает подготовленный SSLContext внутрь модулей edge_tts."""
    try:
        import edge_tts.communicate as edge_comm
        import edge_tts.network as edge_net

        edge_net.SSL_CTX = ctx
        edge_comm.SSL_CTX = ctx
    except Exception:
        pass


async def _edge_tts_stream_once(
    text: str,
    voice: str,
    out_audio_path: Path,
    ssl_mode: int = 0,
    proxy: Optional[str] = None,
) -> List[WordTiming]:
    """Выполняет одну попытку потокового синтеза речи через edge-tts с WordBoundary и выбранным режимом TLS."""
    ctx = _build_ssl_context(ssl_mode)
    _apply_edge_ssl_context(ctx)

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        boundary="WordBoundary",
        proxy=proxy,
        connect_timeout=10,
        receive_timeout=35,
    )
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


def _split_text_clauses(text: str, max_chars: int = 175) -> List[str]:
    """Делит текст сцены на короткие фразы (<= max_chars) по границам предложений и запятым для Google TTS."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()]
    clauses: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            clauses.append(sent)
            continue
        subparts = [p.strip() for p in re.split(r"(?<=[,;:—])\s+", sent) if p.strip()]
        buf = ""
        for part in subparts:
            if len(part) > max_chars:
                if buf:
                    clauses.append(buf)
                    buf = ""
                cur_w: List[str] = []
                cur_len = 0
                for w in part.split():
                    if cur_w and cur_len + 1 + len(w) > max_chars:
                        clauses.append(" ".join(cur_w))
                        cur_w = [w]
                        cur_len = len(w)
                    else:
                        cur_w.append(w)
                        cur_len += len(w) + (1 if len(cur_w) > 1 else 0)
                if cur_w:
                    clauses.append(" ".join(cur_w))
            elif not buf:
                buf = part
            elif len(buf) + 1 + len(part) <= max_chars:
                buf = f"{buf} {part}"
            else:
                clauses.append(buf)
                buf = part
        if buf:
            clauses.append(buf)
    return clauses or [text.strip()[:max_chars]]


def _align_words_to_audio(
    tokens: Sequence[str],
    audio_path: Path,
    time_offset: float = 0.0,
) -> Tuple[float, List[WordTiming]]:
    """
    Привязывает исходные слова фразы к реальному интервалу звучания голоса в аудиофайле
    пропорционально фонетической длине каждого слова.
    """
    info = probe_media(audio_path)
    dur = max(0.15, info.duration)
    if not tokens:
        return dur, []

    v_start, v_end = 0.04, max(0.10, dur - 0.06)
    try:
        samples = decode_mono_audio(audio_path, sample_rate=16000)
        times, db, thresh = compute_loudness_windows(samples, sample_rate=16000, window_ms=20.0, smooth_windows=3)
        active_idx = np.where(db >= thresh)[0]
        if active_idx.size >= 2:
            v_start = max(0.0, float(times[int(active_idx[0])]) - 0.02)
            v_end = min(dur, float(times[int(active_idx[-1])]) + 0.04)
            if v_end - v_start < 0.12:
                v_start, v_end = 0.02, max(0.12, dur - 0.04)
    except Exception:
        pass

    weights: List[float] = []
    for tok in tokens:
        stem_len = max(2, len(_normalize_word_stem(tok)))
        pause_bonus = 1.6 if re.search(r"[.!?…][»\"')]*$", tok) else (0.8 if re.search(r"[,;:—]$", tok) else 0.0)
        weights.append(float(stem_len) + pause_bonus)

    total_w = max(1e-6, sum(weights))
    span = max(0.08, v_end - v_start)
    cursor = time_offset + v_start
    aligned: List[WordTiming] = []
    for tok, w in zip(tokens, weights):
        w_dur = span * (w / total_w)
        speak_dur = max(0.05, w_dur * 0.92)
        aligned.append(
            WordTiming(
                word=tok,
                start=round(cursor, 3),
                end=round(cursor + speak_dur, 3),
            )
        )
        cursor += w_dur

    return dur, aligned


def _fetch_url_bytes(url: str, proxy: Optional[str] = None, timeout: float = 20.0) -> bytes:
    """Скачивает байты по HTTPS с автоматическим переключением на TLS 1.2 при сбоях SSL."""
    last_exc: Optional[Exception] = None
    for ssl_mode in (0, 1, 2):
        ctx = _build_ssl_context(ssl_mode)
        handlers: List[Any] = [urllib.request.HTTPSHandler(context=ctx)]
        if proxy:
            handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                )
            },
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                data = resp.read()
                if data:
                    return data
        except ssl.SSLError as exc:
            last_exc = exc
            continue
        except urllib.error.URLError as exc:
            last_exc = exc
            if isinstance(getattr(exc, "reason", None), ssl.SSLError):
                continue
            break
        except Exception as exc:
            last_exc = exc
            break
    raise RuntimeError(f"Не удалось получить аудио по HTTPS: {last_exc}")


def _synthesize_google_tts(text: str, out_audio_path: Path, lang: str, proxy: Optional[str] = None) -> TTSResult:
    """Резервный синтез живой человеческой речи через Google Translate TTS (работает при блокировке Bing Speech)."""
    clauses = _split_text_clauses(text, max_chars=175)
    endpoints = (
        "https://translate.googleapis.com/translate_tts",
        "https://translate.google.com/translate_tts",
    )

    with TempWorkDir(prefix="aimontage_gtts_") as tmp_dir:
        part_files: List[Path] = []
        all_words: List[WordTiming] = []
        cursor = 0.0

        for idx, clause in enumerate(clauses):
            q = urllib.parse.quote(clause)
            mp3_bytes: Optional[bytes] = None
            last_err: Optional[Exception] = None
            for base_ep in endpoints:
                url = f"{base_ep}?ie=UTF-8&client=tw-ob&tl={lang}&q={q}"
                try:
                    mp3_bytes = _fetch_url_bytes(url, proxy=proxy, timeout=20.0)
                    if mp3_bytes and len(mp3_bytes) > 128:
                        break
                except Exception as exc:
                    last_err = exc
            if not mp3_bytes or len(mp3_bytes) <= 128:
                raise RuntimeError(f"Google TTS не вернул аудиоданных ({last_err})")

            part_path = tmp_dir / f"gtts_{idx:03d}.mp3"
            part_path.write_bytes(mp3_bytes)
            part_files.append(part_path)

            raw_tokens = [tok for tok in clause.strip().split() if tok]
            merged_tokens: List[str] = []
            for tok in raw_tokens:
                if tok in {"—", "–", "-"} and merged_tokens:
                    merged_tokens[-1] = f"{merged_tokens[-1]} {tok}"
                else:
                    merged_tokens.append(tok)

            part_dur, part_words = _align_words_to_audio(merged_tokens, part_path, time_offset=cursor)
            all_words.extend(part_words)
            cursor += part_dur

        out_audio_path.parent.mkdir(parents=True, exist_ok=True)
        if len(part_files) == 1 and out_audio_path.suffix.lower() == ".mp3":
            shutil.copy2(part_files[0], out_audio_path)
        else:
            in_args: List[str] = []
            for pf in part_files:
                in_args.extend(["-i", str(pf)])
            fc = "".join(f"[{i}:a]" for i in range(len(part_files))) + f"concat=n={len(part_files)}:v=0:a=1[outa]"
            codec_args = (
                ["-c:a", "pcm_s16le"]
                if out_audio_path.suffix.lower() == ".wav"
                else ["-c:a", "aac", "-b:a", "128k"]
                if out_audio_path.suffix.lower() in (".m4a", ".aac")
                else ["-c:a", "libmp3lame", "-q:a", "3"]
            )
            run_ffmpeg(
                in_args,
                ["-map", "[outa]", *codec_args, str(out_audio_path)],
                filter_complex=fc,
                work_dir=tmp_dir,
                desc="склейка фраз Google TTS",
            )

    final_info = probe_media(out_audio_path)
    return TTSResult(
        audio_path=out_audio_path,
        duration=final_info.duration,
        voice=f"google-tts-{lang}",
        words=all_words,
    )


def _synthesize_windows_sapi(text: str, out_audio_path: Path, lang: str) -> TTSResult:
    """Локальный офлайн-синтез живым системным голосом Windows (SAPI5: Microsoft Irina / Pavel / Zira)."""
    if os.name != "nt":
        raise RuntimeError("Windows SAPI5 доступен только на ОС Windows.")

    ps_bin = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_bin:
        raise RuntimeError("Не найден интерпретатор PowerShell для вызова System.Speech.")

    with TempWorkDir(prefix="aimontage_sapi_") as tmp_dir:
        txt_file = tmp_dir / "input.txt"
        wav_file = tmp_dir / "sapi_out.wav"
        ps_script = tmp_dir / "speak.ps1"
        txt_file.write_text(text, encoding="utf-8")

        lang_prefix = "ru-" if lang == "ru" else "en-"
        script_body = (
            "param([string]$TxtPath, [string]$WavPath, [string]$LangPrefix)\n"
            "Add-Type -AssemblyName System.Speech\n"
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled }\n"
            "$match = $voices | Where-Object { $_.VoiceInfo.Culture.Name -like \"$LangPrefix*\" } | Select-Object -First 1\n"
            "if ($match) { $synth.SelectVoice($match.VoiceInfo.Name) }\n"
            "$synth.Rate = 1\n"
            "$content = [System.IO.File]::ReadAllText($TxtPath, [System.Text.Encoding]::UTF8)\n"
            "$synth.SetOutputToWaveFile($WavPath)\n"
            "$synth.Speak($content)\n"
            "$synth.Dispose()\n"
        )
        ps_script.write_text(script_body, encoding="utf-8")

        proc = subprocess.run(
            [
                ps_bin,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_script),
                str(txt_file),
                str(wav_file),
                lang_prefix,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not wav_file.is_file() or wav_file.stat().st_size < 256:
            raise RuntimeError(f"Не удалось озвучить текст через Windows SAPI5: {proc.stderr.strip()}")

        out_audio_path.parent.mkdir(parents=True, exist_ok=True)
        if out_audio_path.suffix.lower() == ".wav":
            shutil.copy2(wav_file, out_audio_path)
        else:
            run_ffmpeg(
                ["-i", str(wav_file)],
                ["-c:a", "libmp3lame", "-q:a", "3", str(out_audio_path)],
                work_dir=tmp_dir,
                desc="кодирование Windows SAPI5",
            )

    tokens = [tok for tok in text.strip().split() if tok]
    merged: List[str] = []
    for tok in tokens:
        if tok in {"—", "–", "-"} and merged:
            merged[-1] = f"{merged[0 if len(merged) == 1 else -1]} {tok}" if len(merged) == 1 else f"{merged[-1]} {tok}"
        else:
            merged.append(tok)

    dur, words = _align_words_to_audio(merged, out_audio_path, time_offset=0.0)
    return TTSResult(audio_path=out_audio_path, duration=dur, voice=f"windows-sapi-{lang}", words=words)


def _synthesize_offline_speech(text: str, out_audio_path: Path, voice: str) -> TTSResult:
    """Формантный офлайн-синтез с точными таймингами слов и паузами (для изолированных тестовых сред без сети и ОС-голосов)."""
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
    Каскадный синтез речи с защитой от сетевых/SSL/DPI блокировок:
    1. Microsoft Edge Neural TTS (с автопереключением TLS 1.3 -> TLS 1.2 при INVALID_SESSION_ID и поддержкой прокси);
    2. При недоступности серверов Bing — живой голос Google Translate TTS (RU/EN);
    3. При полном отсутствии интернета на Windows — системный голос Windows SAPI5 (Microsoft Irina/Pavel);
    4. Резервный акустический синтезатор (для полностью изолированных тестовых сред).
    """
    global _PREFERRED_SSL_MODE, _EDGE_TTS_UNREACHABLE

    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        raise MontageError("Передан пустой текст для синтеза речи.")

    chosen_voice = select_voice_for_text(clean_text, voice)
    lang = detect_text_language(clean_text)
    out_audio_path = Path(out_audio_path)

    if os.environ.get("AIMONTAGE_OFFLINE") == "1":
        return _synthesize_offline_speech(clean_text, out_audio_path, chosen_voice)

    proxy = _detect_tts_proxy()

    # Уровень 1: Microsoft Edge TTS (с обходом TLS 1.3 INVALID_SESSION_ID через TLS 1.2)
    if not _EDGE_TTS_UNREACHABLE:
        ssl_schedule = [_PREFERRED_SSL_MODE] + [m for m in (0, 1, 2) if m != _PREFERRED_SSL_MODE]
        max_attempts = max(1, retries)
        for attempt in range(1, max_attempts + 1):
            ssl_mode = ssl_schedule[min(attempt - 1, len(ssl_schedule) - 1)]
            try:
                raw_words = asyncio.run(
                    _edge_tts_stream_once(clean_text, chosen_voice, out_audio_path, ssl_mode=ssl_mode, proxy=proxy)
                )
                _PREFERRED_SSL_MODE = ssl_mode
                info = probe_media(out_audio_path)
                if not raw_words:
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
                mode_label = ("TLS-авто", "TLS-1.2", "TLS-1.2-совместимый")[ssl_mode]
                log_warn(f"Сбой edge-tts ({mode_label}, попытка {attempt}/{max_attempts}): {exc}")
                if attempt < max_attempts:
                    time.sleep(0.5)

        _EDGE_TTS_UNREACHABLE = True
        log_warn(
            "Сервер Microsoft Edge TTS недоступен (блокировка провайдера / DPI / SSL) — "
            "переключаемся на резервный голосовой движок Google TTS."
        )

    # Уровень 2: Google Translate Neural TTS (работает в РФ без VPN/прокси)
    try:
        res = _synthesize_google_tts(clean_text, out_audio_path, lang=lang, proxy=proxy)
        log_info(f"Озвучка выполнена через резервный движок ({res.voice}, {res.duration:.2f} с).")
        return res
    except Exception as g_exc:
        log_warn(f"Резервный Google TTS также недоступен ({g_exc}).")

    # Уровень 3: Встроенный системный голос Windows SAPI5 (работает полностью офлайн на Windows)
    if os.name == "nt":
        try:
            res = _synthesize_windows_sapi(clean_text, out_audio_path, lang=lang)
            log_info(f"Озвучка выполнена системным голосом Windows ({res.voice}, {res.duration:.2f} с).")
            return res
        except Exception as w_exc:
            log_warn(f"Системный синтезатор Windows SAPI5 недоступен ({w_exc}).")

    # Уровень 4: Локальный формантный синтез, чтобы рендер видео гарантированно завершился
    log_warn("Все внешние голосовые движки недоступны — используется автономный синтезатор.")
    return _synthesize_offline_speech(clean_text, out_audio_path, chosen_voice)
