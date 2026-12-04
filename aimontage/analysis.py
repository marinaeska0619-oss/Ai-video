"""Анализ видео и аудио: профиль кадров, выбор лучшего фрагмента, детект битов, центр лица и громкость."""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .utils import MontageError, ensure_ffmpeg, get_resource_roots, probe_media


@dataclass
class VideoProfile:
    """Временной профиль визуальных характеристик видео."""

    duration: float
    timestamps: np.ndarray
    motion: np.ndarray
    sharpness: np.ndarray
    brightness: np.ndarray
    bad_exposure: np.ndarray
    scene_cuts: List[float] = field(default_factory=list)


@dataclass
class BestSegment:
    """Результат выбора оптимального фрагмента внутри клипа (--smart)."""

    start: float
    end: float
    score: float
    motion_z: float
    sharpness_z: float
    exposure_penalty: float
    scene_cuts_in_window: int


@dataclass
class BeatInfo:
    """Результат детекта темпа и фазы битов музыкального трека."""

    bpm: float
    period: float
    phase: float
    first_beat: float
    beats: List[float]


def decode_mono_audio(
    media_path: Path,
    sample_rate: int = 16000,
    max_duration: Optional[float] = None,
) -> np.ndarray:
    """Декодирует аудиодорожку через ffmpeg в 1D numpy-массив float32 mono (без PyAV)."""
    ffmpeg_bin, _ = ensure_ffmpeg()
    info = probe_media(media_path)
    if not info.has_audio and info.path.suffix.lower() not in {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}:
        return np.zeros(0, dtype=np.float32)

    cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if max_duration is not None and max_duration > 0:
        cmd.extend(["-t", f"{max_duration:.3f}"])
    cmd.extend(
        [
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _zscore(arr: np.ndarray) -> np.ndarray:
    """Вычисляет z-оценку массива с защитой от нулевой дисперсии."""
    if arr.size == 0:
        return arr
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr.astype(np.float64) - mean) / std


def analyze_video_profile(
    video_path: Path,
    sample_fps: float = 4.0,
    max_width: int = 320,
) -> VideoProfile:
    """
    Строит покадровый профиль видео (движение, резкость, яркость, засветы/темнота, смены сцен)
    в потоковом режиме с низким потреблением памяти (< 50 МБ RAM).
    """
    info = probe_media(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MontageError(f"OpenCV не смог открыть видеофайл: {video_path}")

    native_fps = info.fps if info.fps > 1.0 else (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(native_fps / max(0.5, sample_fps))))

    timestamps: List[float] = []
    motions: List[float] = []
    sharpnesses: List[float] = []
    brightnesses: List[float] = []
    bad_exposures: List[float] = []
    hist_diffs: List[float] = []

    prev_gray: Optional[np.ndarray] = None
    prev_hist: Optional[np.ndarray] = None
    frame_idx = 0

    try:
        while True:
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            h, w = frame.shape[:2]
            if w > max_width and w > 0:
                new_h = max(16, int(round(h * max_width / w)))
                small = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            else:
                small = frame

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            t_sec = frame_idx / native_fps

            # Яркость и доля слишком тёмных / пересвеченных пикселей
            mean_lum = float(np.mean(gray))
            dark_frac = float(np.mean(gray < 25))
            bright_frac = float(np.mean(gray > 245))
            bad_exp = 0.0
            if mean_lum < 38.0 or dark_frac > 0.68:
                bad_exp = max(bad_exp, min(1.0, (42.0 - min(mean_lum, 42.0)) / 30.0 + dark_frac * 0.5))
            if mean_lum > 222.0 or bright_frac > 0.50:
                bad_exp = max(bad_exp, min(1.0, (max(mean_lum, 218.0) - 218.0) / 30.0 + bright_frac * 0.6))

            # Резкость через дисперсию оператора Лапласа
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            # Движение и различие гистограмм для детекта склеек/смен сцен
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)

            if prev_gray is not None and prev_gray.shape == gray.shape:
                mot = float(np.mean(cv2.absdiff(gray, prev_gray)))
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)) if prev_hist is not None else 1.0
                h_diff = max(0.0, 1.0 - corr)
            else:
                mot = 0.0
                h_diff = 0.0

            timestamps.append(t_sec)
            motions.append(mot)
            sharpnesses.append(sharp)
            brightnesses.append(mean_lum)
            bad_exposures.append(bad_exp)
            hist_diffs.append(h_diff)

            prev_gray = gray
            prev_hist = hist
            frame_idx += 1
    finally:
        cap.release()

    if not timestamps:
        return VideoProfile(
            duration=info.duration,
            timestamps=np.array([0.0]),
            motion=np.array([0.0]),
            sharpness=np.array([0.0]),
            brightness=np.array([128.0]),
            bad_exposure=np.array([0.0]),
            scene_cuts=[],
        )

    if len(motions) > 1:
        motions[0] = motions[1]

    ts_arr = np.asarray(timestamps, dtype=np.float64)
    mot_arr = np.asarray(motions, dtype=np.float64)
    med_mot = max(2.0, float(np.median(mot_arr)))

    scene_cuts: List[float] = []
    for i in range(1, len(ts_arr)):
        if hist_diffs[i] > 0.30 and mot_arr[i] > 2.6 * med_mot:
            if not scene_cuts or (ts_arr[i] - scene_cuts[-1]) >= 0.45:
                scene_cuts.append(float(ts_arr[i]))

    return VideoProfile(
        duration=max(info.duration, float(ts_arr[-1])),
        timestamps=ts_arr,
        motion=mot_arr,
        sharpness=np.asarray(sharpnesses, dtype=np.float64),
        brightness=np.asarray(brightnesses, dtype=np.float64),
        bad_exposure=np.asarray(bad_exposures, dtype=np.float64),
        scene_cuts=scene_cuts,
    )


def select_best_segment(profile: VideoProfile, seg_len: float) -> BestSegment:
    """
    Находит самый удачный фрагмент длины seg_len:
    score = 0.6 * z(motion) + 0.4 * z(sharpness) - штраф_экспозиции - штраф_смены_сцен.
    """
    total_dur = profile.duration
    if seg_len >= total_dur - 0.05 or profile.timestamps.size <= 1:
        return BestSegment(
            start=0.0,
            end=max(0.1, min(total_dur, seg_len)),
            score=0.0,
            motion_z=0.0,
            sharpness_z=0.0,
            exposure_penalty=0.0,
            scene_cuts_in_window=0,
        )

    z_mot = _zscore(profile.motion)
    z_sharp = _zscore(profile.sharpness)
    ts = profile.timestamps
    max_start = max(0.0, total_dur - seg_len)

    best: Optional[BestSegment] = None
    cuts_arr = np.asarray(profile.scene_cuts, dtype=np.float64)

    for s in ts:
        if s > max_start + 1e-6:
            break
        e = s + seg_len
        mask = (ts >= s) & (ts <= e)
        if not np.any(mask):
            continue

        mz = float(np.mean(z_mot[mask]))
        sz = float(np.mean(z_sharp[mask]))
        exp_pen = 1.6 * float(np.mean(profile.bad_exposure[mask]))
        n_cuts = int(np.sum((cuts_arr > s + 0.12) & (cuts_arr < e - 0.12))) if cuts_arr.size else 0
        cut_pen = 1.25 * n_cuts
        score = 0.6 * mz + 0.4 * sz - exp_pen - cut_pen

        if best is None or score > best.score:
            best = BestSegment(
                start=round(float(s), 3),
                end=round(float(e), 3),
                score=round(score, 4),
                motion_z=round(mz, 4),
                sharpness_z=round(sz, 4),
                exposure_penalty=round(exp_pen, 4),
                scene_cuts_in_window=n_cuts,
            )

    assert best is not None
    return best


def detect_beats(
    audio_path: Path,
    min_bpm: float = 70.0,
    max_bpm: float = 180.0,
) -> BeatInfo:
    """
    Определяет темп (70–180 BPM) через spectral flux и автокорреляцию,
    а также фазу битов и позицию первого сильного бита.
    """
    sr = 22050
    samples = decode_mono_audio(audio_path, sample_rate=sr, max_duration=90.0)
    if samples.size < sr * 2:
        period = 0.5
        return BeatInfo(bpm=120.0, period=period, phase=0.0, first_beat=0.0, beats=[0.0, 0.5, 1.0])

    win_size = 1024
    hop_size = 256
    env_fps = sr / hop_size

    n_frames = 1 + (samples.size - win_size) // hop_size
    strides = (samples.strides[0] * hop_size, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, win_size), strides=strides)
    window = np.hanning(win_size).astype(np.float32)

    # Пакетный расчёт STFT для экономии оперативной памяти
    flux = np.zeros(n_frames, dtype=np.float64)
    prev_mag: Optional[np.ndarray] = None
    chunk = 512
    for start_f in range(0, n_frames, chunk):
        end_f = min(n_frames, start_f + chunk)
        spec = np.fft.rfft(frames[start_f:end_f] * window, axis=1)
        mag = np.log1p(10.0 * np.abs(spec))
        if prev_mag is not None:
            diff0 = np.maximum(0.0, mag[0] - prev_mag)
            flux[start_f] = float(np.sum(diff0))
        if end_f - start_f > 1:
            diffs = np.maximum(0.0, mag[1:] - mag[:-1])
            flux[start_f + 1 : end_f] = np.sum(diffs, axis=1)
        prev_mag = mag[-1]

    # Вычитаем локальное скользящее среднее для выделения ударных транзиентов
    k_local = max(3, int(round(0.25 * env_fps)))
    kernel = np.ones(k_local, dtype=np.float64) / k_local
    local_mean = np.convolve(flux, kernel, mode="same")
    onset = np.maximum(0.0, flux - local_mean)

    if float(np.max(onset)) < 1e-8:
        return BeatInfo(bpm=120.0, period=0.5, phase=0.0, first_beat=0.0, beats=[0.0, 0.5, 1.0])

    # Автокорреляция через БПФ в диапазоне лагов 70..180 BPM
    onset_z = onset - np.mean(onset)
    n_fft = 1 << (2 * n_frames - 1).bit_length()
    ac_full = np.fft.irfft(np.abs(np.fft.rfft(onset_z, n=n_fft)) ** 2, n=n_fft)[:n_frames]
    norm = np.arange(n_frames, 0, -1, dtype=np.float64)
    ac = ac_full / norm

    min_lag = max(2, int(math.floor(env_fps * 60.0 / max_bpm)))
    max_lag = min(n_frames - 2, int(math.ceil(env_fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return BeatInfo(bpm=120.0, period=0.5, phase=0.0, first_beat=0.0, beats=[0.0, 0.5, 1.0])

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * env_fps / lags
    # Мягкое перцептивное взвешивание вокруг естественного темпа 120 BPM против субгармоник
    prior = np.exp(-0.5 * ((np.log2(bpms / 120.0)) / 0.75) ** 2)
    weighted_ac = ac[min_lag : max_lag + 1] * (0.75 + 0.25 * prior)

    best_idx = int(np.argmax(weighted_ac))
    best_lag = min_lag + best_idx

    # Параболическая интерполяция пика автокорреляции для субкадровой точности темпа
    refined_lag = float(best_lag)
    if 1 <= best_lag < n_frames - 1:
        y0, y1, y2 = ac[best_lag - 1], ac[best_lag], ac[best_lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            refined_lag = best_lag + delta

    period = refined_lag / env_fps
    bpm = 60.0 / period

    # Поиск оптимальной фазы битов на сетке [0, period)
    lag_steps = max(2, int(round(refined_lag)))
    best_phase_frame = 0
    best_phase_energy = -1.0
    for pf in range(lag_steps):
        grid = np.arange(pf, n_frames, lag_steps)
        # Суммируем энергию в узком окне +-1 отсчёт вокруг доли
        e_sum = float(np.sum(onset[grid]))
        if grid[0] > 0:
            e_sum += 0.5 * float(np.sum(onset[np.maximum(0, grid - 1)]))
        if e_sum > best_phase_energy:
            best_phase_energy = e_sum
            best_phase_frame = pf

    phase = best_phase_frame / env_fps
    total_audio_dur = samples.size / sr
    n_beats = int(math.floor((total_audio_dur - phase) / period)) + 1
    beat_times = [round(phase + k * period, 4) for k in range(max(1, n_beats)) if phase + k * period <= total_audio_dur]

    # Определяем первый реальный слышимый бит (пропуская тишину во вступлении трека)
    beat_frames = [min(n_frames - 1, int(round(bt * env_fps))) for bt in beat_times]
    beat_strengths = onset[beat_frames] if beat_frames else np.array([1.0])
    active_thresh = 0.18 * float(np.percentile(beat_strengths, 85)) if beat_strengths.size else 0.0
    first_beat = beat_times[0] if beat_times else 0.0
    for bt, bf in zip(beat_times, beat_frames):
        w0 = max(0, bf - 2)
        w1 = min(n_frames, bf + 3)
        if float(np.max(onset[w0:w1])) >= active_thresh:
            first_beat = bt
            break

    return BeatInfo(
        bpm=round(bpm, 2),
        period=round(period, 4),
        phase=round(phase, 4),
        first_beat=round(first_beat, 4),
        beats=beat_times,
    )


def detect_face_center(
    video_path: Path,
    start: float,
    end: float,
    sample_count: int = 16,
) -> Optional[Tuple[float, float]]:
    """
    Определяет медианную относительную позицию центра лица (x, y в [0..1])
    на интервале [start, end] с помощью Haar cascade. Если лица нет — возвращает None.
    """
    if not hasattr(cv2, "CascadeClassifier"):
        return None

    xml_name = "haarcascade_frontalface_default.xml"
    xml_candidates: List[Path] = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        xml_candidates.append(Path(cv2.data.haarcascades) / xml_name)
    for root in get_resource_roots():
        xml_candidates.append(root / "cv2" / "data" / xml_name)
        xml_candidates.append(root / xml_name)

    xml_path = next((str(p) for p in xml_candidates if p.is_file()), None)
    if not xml_path:
        return None

    detector = cv2.CascadeClassifier(xml_path)
    if detector.empty():
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    dur = max(0.2, end - start)
    times = np.linspace(start + 0.05 * dur, max(start + 0.05 * dur, end - 0.05 * dur), num=max(4, sample_count))
    xs: List[float] = []
    ys: List[float] = []

    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            if fw <= 0 or fh <= 0:
                continue

            target_w = min(480, fw)
            scale = target_w / fw
            target_h = max(32, int(round(fh * scale)))
            small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

            min_side = max(24, int(round(min(target_w, target_h) * 0.10)))
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(min_side, min_side),
            )
            if len(faces) > 0:
                # Берём самое крупное лицо в кадре
                bx, by, bw, bh = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
                xs.append(float((bx + bw / 2.0) / target_w))
                ys.append(float((by + bh / 2.0) / target_h))
    finally:
        cap.release()

    if len(xs) < 2:
        return None

    return round(float(np.median(xs)), 4), round(float(np.median(ys)), 4)


def compute_loudness_windows(
    audio: np.ndarray,
    sample_rate: int = 16000,
    window_ms: float = 20.0,
    smooth_windows: int = 5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Вычисляет громкость в дБ окнами по 20 мс со сглаживанием скользящим максимумом
    и автоматический порог речи: шум + 30% * (пик - шум), но не ниже -55 дБ.
    Возвращает (центры_окон_сек, сглаженные_дБ, автопорог_дБ).
    """
    win_samples = max(1, int(round(sample_rate * window_ms / 1000.0)))
    n_win = audio.size // win_samples
    if n_win == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), -40.0

    trimmed = audio[: n_win * win_samples].reshape(n_win, win_samples)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # Сглаживание скользящим максимумом (симметричное окно smooth_windows)
    k = max(1, int(smooth_windows))
    if k > 1 and n_win >= k:
        pad_left = k // 2
        pad_right = k - 1 - pad_left
        padded = np.pad(db, (pad_left, pad_right), mode="edge")
        shape = (n_win, k)
        strides = (padded.strides[0], padded.strides[0])
        db_smooth = np.max(np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides), axis=1)
    else:
        db_smooth = db

    noise_db = max(-75.0, float(np.percentile(db_smooth, 10)))
    peak_db = float(np.percentile(db_smooth, 98))
    auto_threshold = max(-55.0, noise_db + 0.30 * max(0.0, peak_db - noise_db))

    dt = window_ms / 1000.0
    times = (np.arange(n_win, dtype=np.float64) + 0.5) * dt
    return times, db_smooth, round(auto_threshold, 2)
