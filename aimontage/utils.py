"""Общие утилиты FFmpeg/ffprobe, нормализация клипов, переходы, титры и субтитры SRT/ASS."""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_TRANSITIONS = ("fade", "dissolve", "slideleft", "circleopen", "zoomin")
ASPECT_RATIOS: Dict[str, Tuple[float, float]] = {
    "16:9": (16.0, 9.0),
    "9:16": (9.0, 16.0),
    "1:1": (1.0, 1.0),
    "4:5": (4.0, 5.0),
    "4:3": (4.0, 3.0),
    "3:4": (3.0, 4.0),
    "21:9": (21.0, 9.0),
    "16:10": (16.0, 10.0),
    "19:9": (19.0, 9.0),
    "9:19": (9.0, 19.0),
}


class MontageError(RuntimeError):
    """Прикладная ошибка видеомонтажа с понятным сообщением для пользователя."""


@dataclass
class WordTiming:
    """Тайминг отдельного слова в секундах."""

    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class MediaInfo:
    """Метаданные медиафайла, полученные через ffprobe."""

    path: Path
    duration: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool
    rotation: int = 0
    is_image: bool = False


class TempWorkDir:
    """Контекстный менеджер временной директории с гарантированной очисткой."""

    def __init__(self, prefix: str = "aimontage_") -> None:
        self.path: Optional[Path] = None
        self._prefix = prefix

    def __enter__(self) -> Path:
        self.path = Path(tempfile.mkdtemp(prefix=self._prefix))
        return self.path

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.path and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)


def log_info(msg: str) -> None:
    """Вывод информационного сообщения о прогрессе в консоль."""
    print(f"[AI Montage] {msg}", flush=True)


def log_warn(msg: str) -> None:
    """Вывод предупреждения в консоль."""
    print(f"[ПРЕДУПРЕЖДЕНИЕ] {msg}", file=sys.stderr, flush=True)


def log_error(msg: str) -> None:
    """Вывод сообщения об ошибке в консоль."""
    print(f"[ОШИБКА] {msg}", file=sys.stderr, flush=True)


def round_even(value: float) -> int:
    """Округление до ближайшего чётного целого числа (>= 2) для совместимости с yuv420p."""
    n = max(2, int(round(value)))
    return n if n % 2 == 0 else n + 1


def normalize_aspect_string(aspect: str) -> str:
    """Нормализует запись соотношения сторон (например '19/9', '16x9', '16;9' -> '19:9', '16:9')."""
    cleaned = aspect.strip().lower().replace(",", ".")
    cleaned = re.sub(r"\s+", "", cleaned)
    for sep in ("/", ";", "x", "х", "*"):
        cleaned = cleaned.replace(sep, ":")
    return cleaned


def parse_aspect_ratio(aspect: str) -> Tuple[float, float]:
    """Разбирает соотношение сторон Ш:В (стандартные пресеты и произвольные, например 19:9 или 21:9)."""
    norm = normalize_aspect_string(aspect)
    if norm in ASPECT_RATIOS:
        return ASPECT_RATIOS[norm]
    match = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", norm)
    if match:
        aw, ah = float(match.group(1)), float(match.group(2))
        if aw > 0 and ah > 0 and 0.2 <= (aw / ah) <= 5.0:
            return aw, ah
    raise MontageError(
        f"Неподдерживаемое соотношение сторон: '{aspect}'. "
        "Укажите формат вида Ш:В, например: 16:9, 9:16, 1:1, 4:5, 4:3, 19:9, 21:9."
    )


def resolve_dimensions(aspect: str, base_height: int) -> Tuple[int, int]:
    """Вычисляет чётные (width, height) по соотношению сторон и базовому разрешению (720/1080)."""
    aw, ah = parse_aspect_ratio(aspect)
    if aw >= ah:
        h = round_even(base_height)
        w = round_even(base_height * aw / ah)
    else:
        w = round_even(base_height)
        h = round_even(base_height * ah / aw)
    return w, h


def get_resource_roots() -> List[Path]:
    """Возвращает список базовых директорий для поиска встроенных ресурсов (PyInstaller .exe и исходники)."""
    roots: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        roots.append(exe_dir)
        roots.append(exe_dir / "_internal")
    roots.append(Path(__file__).resolve().parent.parent)
    return roots


def _find_bundled_tool(tool_name: str) -> Optional[str]:
    """Ищет исполняемый файл (ffmpeg/ffprobe) во встроенных папках сборки или проекта."""
    exe_names = [f"{tool_name}.exe", tool_name] if os.name == "nt" else [tool_name]
    for root in get_resource_roots():
        for subdir in (root / "bin", root):
            for name in exe_names:
                candidate = subdir / name
                if candidate.is_file():
                    return str(candidate.resolve())
    return shutil.which(tool_name)


@lru_cache(maxsize=1)
def ensure_ffmpeg() -> Tuple[str, str]:
    """Проверяет наличие ffmpeg и ffprobe (внутри .exe, в папке bin/ или в PATH) и возвращает пути к ним."""
    env_ffmpeg = os.environ.get("AIMONTAGE_FFMPEG", "").strip()
    env_ffprobe = os.environ.get("AIMONTAGE_FFPROBE", "").strip()
    ffmpeg_bin = env_ffmpeg if (env_ffmpeg and Path(env_ffmpeg).is_file()) else _find_bundled_tool("ffmpeg")
    ffprobe_bin = env_ffprobe if (env_ffprobe and Path(env_ffprobe).is_file()) else _find_bundled_tool("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise MontageError(
            "Не найдены утилиты ffmpeg/ffprobe (ни в папке bin/, ни в системном PATH).\n"
            "Запустите: python build_exe.py --prepare-only (на Windows скачает FFmpeg автоматически)\n"
            "или установите FFmpeg вручную (winget install Gyan.FFmpeg / apt install ffmpeg / brew install ffmpeg)."
        )
    bin_dir = str(Path(ffmpeg_bin).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    if bin_dir not in cur_path.split(os.pathsep):
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir
    return ffmpeg_bin, ffprobe_bin


@lru_cache(maxsize=1)
def get_filter_script_flag() -> str:
    """Возвращает флаг передачи файла графа фильтров (-filter_complex_script или -/filter_complex для FFmpeg 8+)."""
    ffmpeg_bin, _ = ensure_ffmpeg()
    proc = subprocess.run(
        [ffmpeg_bin, "-h", "full"],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if "filter_complex_script" in proc.stdout:
        return "-filter_complex_script"
    return "-/filter_complex"


@lru_cache(maxsize=1)
def find_font_bold() -> Tuple[str, str]:
    """Ищет жирный шрифт с поддержкой кириллицы (DejaVu Sans Bold / Arial Bold) и возвращает (путь, папка)."""
    for root in get_resource_roots():
        for rel in ("fonts/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
            bundled = root / rel
            if bundled.is_file():
                resolved = bundled.resolve()
                return str(resolved), str(resolved.parent)

    win_dir = Path(os.environ.get("WINDIR", "C:/Windows"))
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/local/share/fonts/DejaVuSans-Bold.ttf"),
        Path("/Library/Fonts/DejaVuSans-Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        win_dir / "Fonts" / "DejaVuSans-Bold.ttf",
        win_dir / "Fonts" / "arialbd.ttf",
        win_dir / "Fonts" / "segoeuib.ttf",
        win_dir / "Fonts" / "tahomabd.ttf",
        win_dir / "Fonts" / "calibrib.ttf",
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            resolved = p.resolve()
            return str(resolved), str(resolved.parent)

    fc_match = shutil.which("fc-match")
    if fc_match:
        proc = subprocess.run(
            [fc_match, "-f", "%{file}", "DejaVu Sans:style=Bold"],
            capture_output=True,
            text=True,
            check=False,
        )
        matched = proc.stdout.strip()
        if matched and Path(matched).is_file():
            p = Path(matched).resolve()
            return str(p), str(p.parent)

    raise MontageError("Не найден шрифт с поддержкой кириллицы (DejaVuSans-Bold.ttf или Arial Bold).")


def get_ass_font_family(font_path: str) -> str:
    """Определяет имя семейства шрифта для ASS-стиля по имени файла шрифта."""
    low = Path(font_path).name.lower()
    if "dejavu" in low:
        return "DejaVu Sans"
    if "segoe" in low:
        return "Segoe UI"
    if "tahoma" in low:
        return "Tahoma"
    if "calibri" in low:
        return "Calibri"
    return "Arial"


def escape_filter_path(path: str | Path) -> str:
    """Экранирует путь файла для безопасной подстановки внутрь опций фильтров FFmpeg."""
    s = str(path).replace("\\", "/")
    s = s.replace(":", "\\:").replace("'", "\\'").replace("[", "\\[").replace("]", "\\]")
    return s


def run_ffmpeg(
    input_args: Sequence[str],
    output_args: Sequence[str],
    filter_complex: Optional[str] = None,
    work_dir: Optional[Path] = None,
    desc: str = "FFmpeg",
) -> None:
    """Запускает FFmpeg; все сложные графы передаются через скрипт фильтров (-filter_complex_script)."""
    ffmpeg_bin, _ = ensure_ffmpeg()
    cmd: List[str] = [ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error"]
    cmd.extend(input_args)

    temp_script: Optional[Path] = None
    try:
        if filter_complex is not None:
            if work_dir is not None:
                work_dir.mkdir(parents=True, exist_ok=True)
                fd, raw_path = tempfile.mkstemp(suffix=".fc", prefix="graph_", dir=str(work_dir))
            else:
                fd, raw_path = tempfile.mkstemp(suffix=".fc", prefix="aimontage_graph_")
            with open(fd, "w", encoding="utf-8") as f:
                f.write(filter_complex)
            temp_script = Path(raw_path)
            cmd.extend([get_filter_script_flag(), str(temp_script)])

        cmd.extend(output_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
        if proc.returncode != 0:
            err_tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
            raise MontageError(f"Ошибка при выполнении {desc} (код {proc.returncode}):\n{err_tail}")
    finally:
        if temp_script is not None and temp_script.exists():
            temp_script.unlink(missing_ok=True)


def _parse_fps(rate_str: str) -> float:
    """Разбирает строку частоты кадров вида '30000/1001' в число float."""
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 30.0
    return float(rate_str)


def probe_media(path: Path) -> MediaInfo:
    """Извлекает параметры медиафайла через ffprobe с учётом телефонного поворота (rotation в side_data)."""
    _, ffprobe_bin = ensure_ffmpeg()
    path = Path(path)
    if not path.is_file():
        raise MontageError(f"Файл не найден: {path}")

    is_image = path.suffix.lower() in IMAGE_EXTENSIONS
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise MontageError(f"Не удалось прочитать метаданные файла {path.name}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rotation = 0
    width, height, fps = 0, 0, 30.0
    if v_stream is not None:
        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
        if fps <= 1.0 or fps > 240.0 or math.isnan(fps):
            fps = 30.0

        # Извлекаем угол поворота из side_data_list или устаревшего тега rotate
        for sd in v_stream.get("side_data_list", []):
            if "rotation" in sd:
                rotation = int(round(float(sd["rotation"]))) % 360
                break
        if rotation == 0:
            rot_tag = (v_stream.get("tags") or {}).get("rotate")
            if rot_tag is not None:
                rotation = int(round(float(rot_tag))) % 360

        # При повороте на 90/270 градусов реальные экранные размеры меняются местами
        if rotation in (90, 270):
            width, height = height, width

    dur_candidates = [
        fmt.get("duration"),
        v_stream.get("duration") if v_stream else None,
        a_stream.get("duration") if a_stream else None,
    ]
    duration = 0.0
    for d in dur_candidates:
        if d is not None:
            try:
                duration = max(duration, float(d))
            except (TypeError, ValueError):
                pass

    return MediaInfo(
        path=path,
        duration=0.0 if is_image else duration,
        width=width,
        height=height,
        fps=fps,
        has_video=v_stream is not None,
        has_audio=(a_stream is not None) and not is_image,
        rotation=rotation,
        is_image=is_image,
    )


def standard_encode_args(fps: int) -> List[str]:
    """Единые параметры кодирования видео и звука (H.264 yuv420p, AAC 48 кГц стерео, +faststart)."""
    return [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(fps), "-metadata:s:v:0", "rotate=0",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        "-movflags", "+faststart",
    ]


def build_framing_filter(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    fit: str = "fill",
    face_center: Optional[Tuple[float, float]] = None,
    in_label: str = "v_in",
    out_label: str = "v_framed",
) -> str:
    """Строит фрагмент графа кадрирования: заполнение (fill), по лицу или вписывание с размытым фоном (fit)."""
    if face_center is not None and src_w > 0 and src_h > 0:
        fx, fy = face_center
        scale_factor = max(out_w / src_w, out_h / src_h)
        sw = max(out_w, round_even(src_w * scale_factor))
        sh = max(out_h, round_even(src_h * scale_factor))
        cx = max(0, min(sw - out_w, int(round(fx * sw - out_w / 2.0))))
        cy = max(0, min(sh - out_h, int(round(fy * sh - out_h / 2.0))))
        return (
            f"[{in_label}]scale={sw}:{sh},crop={out_w}:{out_h}:{cx}:{cy},"
            f"setsar=1,format=yuv420p[{out_label}]"
        )

    if fit == "fit":
        blur_r = max(4, min(24, min(out_w, out_h) // 20))
        return (
            f"[{in_label}]split=2[_bg_{out_label}][_fg_{out_label}];"
            f"[_bg_{out_label}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur={blur_r}:2,eq=brightness=-0.08[_bgb_{out_label}];"
            f"[_fg_{out_label}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[_fgs_{out_label}];"
            f"[_bgb_{out_label}][_fgs_{out_label}]overlay=(W-w)/2:(H-h)/2,"
            f"setsar=1,format=yuv420p[{out_label}]"
        )

    return (
        f"[{in_label}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h},setsar=1,format=yuv420p[{out_label}]"
    )


def normalize_video_clip(
    info: MediaInfo,
    out_path: Path,
    start: float,
    duration: float,
    out_w: int,
    out_h: int,
    fps: int,
    work_dir: Path,
    fit: str = "fill",
    mute: bool = False,
    face_center: Optional[Tuple[float, float]] = None,
) -> Path:
    """Вырезает и приводит видеоклип к единому формату; при отсутствии звука добавляет тишину anullsrc."""
    dur = max(0.1, duration)
    in_args = ["-ss", f"{max(0.0, start):.4f}", "-t", f"{dur:.4f}", "-i", str(info.path)]

    v_pre = f"[0:v]fps={fps},trim=0:{dur:.4f},setpts=PTS-STARTPTS[v_src]"
    v_frame = build_framing_filter(
        info.width,
        info.height,
        out_w,
        out_h,
        fit=fit,
        face_center=face_center,
        in_label="v_src",
        out_label="outv",
    )

    if info.has_audio and not mute:
        a_chain = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"apad=whole_dur={dur:.4f},atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[outa]"
        )
    else:
        a_chain = (
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[outa]"
        )

    fc = f"{v_pre};{v_frame};{a_chain}"
    out_args = ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(out_path)]
    run_ffmpeg(in_args, out_args, filter_complex=fc, work_dir=work_dir, desc=f"нормализация {info.path.name}")
    return out_path


def render_photo_ken_burns(
    image_path: Path,
    out_path: Path,
    duration: float,
    out_w: int,
    out_h: int,
    fps: int,
    work_dir: Path,
    direction: str = "zoom_in",
    audio_path: Optional[Path] = None,
) -> Path:
    """Создаёт видеоклип из изображения с эффектом Ken Burns (с 2x масштабированием без дрожания)."""
    dur = max(0.2, duration)
    frames = max(2, int(round(dur * fps)))
    up_w, up_h = out_w * 2, out_h * 2

    if direction == "zoom_out":
        z_expr = f"1.18-0.18*on/{frames}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif direction == "pan_right":
        z_expr = "1.16"
        x_expr = f"(iw-iw/zoom)*on/{frames}"
        y_expr = "(ih-ih/zoom)/2"
    elif direction == "pan_left":
        z_expr = "1.16"
        x_expr = f"(iw-iw/zoom)*(1-on/{frames})"
        y_expr = "(ih-ih/zoom)/2"
    else:  # zoom_in
        z_expr = f"1.0+0.18*on/{frames}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    in_args = ["-i", str(image_path)]
    if audio_path is not None:
        in_args.extend(["-i", str(audio_path)])
        a_chain = (
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"apad=whole_dur={dur:.4f},atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[outa]"
        )
    else:
        a_chain = (
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[outa]"
        )

    v_chain = (
        f"[0:v]scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},setsar=1,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={out_w}x{out_h}:fps={fps},"
        f"trim=0:{dur:.4f},setpts=PTS-STARTPTS,format=yuv420p[outv]"
    )
    fc = f"{v_chain};{a_chain}"
    out_args = ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(out_path)]
    run_ffmpeg(in_args, out_args, filter_complex=fc, work_dir=work_dir, desc=f"Ken Burns {image_path.name}")
    return out_path


def clamp_transition_duration(durations: Sequence[float], requested: float, transition: str) -> float:
    """Ограничивает длину перехода: не более 40% самого короткого клипа."""
    if transition == "none" or len(durations) < 2 or requested <= 0.0:
        return 0.0
    shortest = min(durations)
    eff = min(requested, 0.4 * shortest)
    return eff if eff >= 0.05 else 0.0


def _concat_batch_xfade(
    clip_paths: Sequence[Path],
    durations: Sequence[float],
    transitions: Sequence[str],
    tr_dur: float,
    out_path: Path,
    fps: int,
    work_dir: Path,
) -> float:
    """Склеивает пакет нормализованных клипов через xfade + acrossfade и возвращает итоговую длину."""
    n = len(clip_paths)
    if n == 1:
        shutil.copy2(clip_paths[0], out_path)
        return durations[0]

    in_args: List[str] = []
    for p in clip_paths:
        in_args.extend(["-i", str(p)])

    lines: List[str] = []
    if tr_dur <= 0.0:
        for i in range(n):
            lines.append(f"[{i}:v]fps={fps},settb=AVTB,setsar=1,format=yuv420p[v{i}]")
            lines.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a{i}]")
        pairs = "".join(f"[v{i}][a{i}]" for i in range(n))
        lines.append(f"{pairs}concat=n={n}:v=1:a=1[outv][outa]")
        total_dur = sum(durations)
    else:
        lines.append(f"[0:v]fps={fps},settb=AVTB,setsar=1,format=yuv420p[vx0]")
        lines.append("[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[ax0]")
        cum_dur = durations[0]
        for i in range(1, n):
            tr_name = transitions[i - 1]
            offset = max(0.0, cum_dur - tr_dur)
            lines.append(f"[{i}:v]fps={fps},settb=AVTB,setsar=1,format=yuv420p[vin{i}]")
            lines.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[ain{i}]")
            v_out = "outv" if i == n - 1 else f"vx{i}"
            a_out = "outa" if i == n - 1 else f"ax{i}"
            lines.append(
                f"[vx{i - 1}][vin{i}]xfade=transition={tr_name}:"
                f"duration={tr_dur:.4f}:offset={offset:.4f}[{v_out}]"
            )
            lines.append(f"[ax{i - 1}][ain{i}]acrossfade=d={tr_dur:.4f}:c1=tri:c2=tri[{a_out}]")
            cum_dur = offset + durations[i]
        total_dur = cum_dur

    fc = ";\n".join(lines)
    out_args = ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(out_path)]
    run_ffmpeg(in_args, out_args, filter_complex=fc, work_dir=work_dir, desc="склейка с переходами")
    return total_dur


def concat_with_transitions(
    clip_paths: Sequence[Path],
    out_path: Path,
    fps: int,
    work_dir: Path,
    transition: str = "fade",
    requested_tr_dur: float = 0.5,
    rng: Optional[random.Random] = None,
) -> Tuple[float, float, List[float], List[str]]:
    """
    Склеивает произвольное число клипов пакетами (экономия RAM < 1 ГБ).
    Возвращает (общая_длина, длина_перехода, старты_клипов, список_переходов).
    """
    if not clip_paths:
        raise MontageError("Список клипов для склейки пуст.")

    actual_durations = [probe_media(p).duration for p in clip_paths]
    tr_dur = clamp_transition_duration(actual_durations, requested_tr_dur, transition)
    rand = rng or random

    chosen_transitions: List[str] = []
    for _ in range(max(0, len(clip_paths) - 1)):
        if tr_dur <= 0.0 or transition == "none":
            chosen_transitions.append("none")
        elif transition == "random":
            chosen_transitions.append(rand.choice(VALID_TRANSITIONS))
        else:
            chosen_transitions.append(transition)

    starts: List[float] = [0.0]
    for i in range(1, len(actual_durations)):
        starts.append(starts[-1] + actual_durations[i - 1] - tr_dur)

    # Пакетная склейка по 8 клипов для гарантированной работы на 1 ГБ RAM
    batch_size = 8
    cur_paths = list(clip_paths)
    cur_durs = list(actual_durations)
    cur_trs = list(chosen_transitions)
    round_idx = 0

    while len(cur_paths) > batch_size:
        next_paths: List[Path] = []
        next_durs: List[float] = []
        next_trs: List[str] = []
        i = 0
        while i < len(cur_paths):
            # Избегаем одиночного «хвоста» из 1 клипа, если можно объединить последние 2..9
            rem = len(cur_paths) - i
            take = rem if rem <= batch_size + 1 else batch_size
            b_paths = cur_paths[i : i + take]
            b_durs = cur_durs[i : i + take]
            b_trs = cur_trs[i : i + take - 1]
            part_out = work_dir / f"xfade_r{round_idx}_b{i}.mp4"
            d_merged = _concat_batch_xfade(b_paths, b_durs, b_trs, tr_dur, part_out, fps, work_dir)
            next_paths.append(part_out)
            next_durs.append(d_merged)
            if i + take < len(cur_paths):
                next_trs.append(cur_trs[i + take - 1])
            i += take
        cur_paths, cur_durs, cur_trs = next_paths, next_durs, next_trs
        round_idx += 1

    total_dur = _concat_batch_xfade(cur_paths, cur_durs, cur_trs, tr_dur, out_path, fps, work_dir)
    return total_dur, tr_dur, starts, chosen_transitions


def finalize_video(
    assembled_video: Path,
    output_path: Path,
    out_w: int,
    out_h: int,
    fps: int,
    work_dir: Path,
    title_text: Optional[str] = None,
    outro_text: Optional[str] = None,
    hook_text: Optional[str] = None,
    ass_path: Optional[Path] = None,
    music_path: Optional[Path] = None,
    music_start: float = 0.0,
    duck_music: bool = True,
    replace_audio_with_music: bool = False,
) -> MediaInfo:
    """Финальная сборка: титр, аутро, крючок, субтитры ASS, музыка с sidechaincompress и loudnorm -15 LUFS."""
    base_info = probe_media(assembled_video)
    total_dur = max(0.2, base_info.duration)
    font_file, fonts_dir = find_font_bold()
    esc_font = escape_filter_path(font_file)
    esc_fonts_dir = escape_filter_path(fonts_dir)

    in_args: List[str] = ["-i", str(assembled_video)]
    if music_path is not None:
        in_args.extend(["-stream_loop", "-1", "-i", str(music_path)])

    v_steps: List[str] = [f"[0:v]fps={fps},format=yuv420p"]

    # Субтитры ASS накладываются до вступительного/финального титра
    if ass_path is not None and ass_path.is_file():
        esc_ass = escape_filter_path(ass_path)
        v_steps.append(f"ass=filename='{esc_ass}':fontsdir='{esc_fonts_dir}'")

    # Заголовок-«крючок» в первые 2,5 секунды (для режима highlights)
    if hook_text:
        hook_dur = min(2.5, total_dur * 0.8)
        hook_file = work_dir / "hook_text.txt"
        hook_file.write_text(_wrap_overlay_text(hook_text, max_chars=26), encoding="utf-8")
        esc_hf = escape_filter_path(hook_file)
        fsize = max(24, int(round(min(out_w, out_h) * 0.052)))
        fade = min(0.3, hook_dur / 3.0)
        alpha = (
            f"if(lt(t,{fade:.3f}),t/{fade:.3f},"
            f"if(lt(t,{hook_dur - fade:.3f}),1,"
            f"if(lt(t,{hook_dur:.3f}),({hook_dur:.3f}-t)/{fade:.3f},0)))"
        )
        box_y = int(round(out_h * 0.09))
        box_h = int(round(fsize * 2.9))
        v_steps.append(
            f"drawbox=x=0:y={box_y}:w=iw:h={box_h}:color=black@0.62:t=fill:enable='between(t,0,{hook_dur:.3f})'"
        )
        v_steps.append(
            f"drawtext=fontfile='{esc_font}':textfile='{esc_hf}':expansion=none:"
            f"fontcolor=yellow:borderw=3:bordercolor=black:fontsize={fsize}:"
            f"line_spacing=8:x=(w-text_w)/2:y={box_y}+({box_h}-text_h)/2:alpha='{alpha}'"
        )

    # Вступительный титр по центру с затемнением кадра и плавным появлением/исчезновением
    if title_text:
        t_dur = min(2.6, max(1.2, total_dur * 0.35))
        fade = min(0.45, t_dur / 3.0)
        t_file = work_dir / "intro_title.txt"
        t_file.write_text(_wrap_overlay_text(title_text, max_chars=28), encoding="utf-8")
        esc_tf = escape_filter_path(t_file)
        fsize = max(28, int(round(min(out_w, out_h) * 0.065)))
        alpha = (
            f"if(lt(t,{fade:.3f}),t/{fade:.3f},"
            f"if(lt(t,{t_dur - fade:.3f}),1,"
            f"if(lt(t,{t_dur:.3f}),({t_dur:.3f}-t)/{fade:.3f},0)))"
        )
        v_steps.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.48:t=fill:enable='between(t,0,{t_dur:.3f})'")
        v_steps.append(
            f"drawtext=fontfile='{esc_font}':textfile='{esc_tf}':expansion=none:"
            f"fontcolor=white:borderw=3:bordercolor=black:fontsize={fsize}:"
            f"line_spacing=10:x=(w-text_w)/2:y=(h-text_h)/2:alpha='{alpha}'"
        )

    # Финальное аутро по центру с затемнением и плавным появлением/исчезновением
    if outro_text and total_dur > 1.8:
        o_dur = min(2.6, max(1.2, total_dur * 0.35))
        t0 = max(0.0, total_dur - o_dur)
        fade = min(0.45, o_dur / 3.0)
        o_file = work_dir / "outro_title.txt"
        o_file.write_text(_wrap_overlay_text(outro_text, max_chars=28), encoding="utf-8")
        esc_of = escape_filter_path(o_file)
        fsize = max(28, int(round(min(out_w, out_h) * 0.062)))
        alpha = (
            f"if(lt(t,{t0:.3f}),0,"
            f"if(lt(t,{t0 + fade:.3f}),(t-{t0:.3f})/{fade:.3f},"
            f"if(lt(t,{total_dur - fade:.3f}),1,"
            f"if(lt(t,{total_dur:.3f}),({total_dur:.3f}-t)/{fade:.3f},0))))"
        )
        v_steps.append(
            f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.52:t=fill:enable='between(t,{t0:.3f},{total_dur:.3f})'"
        )
        v_steps.append(
            f"drawtext=fontfile='{esc_font}':textfile='{esc_of}':expansion=none:"
            f"fontcolor=white:borderw=3:bordercolor=black:fontsize={fsize}:"
            f"line_spacing=10:x=(w-text_w)/2:y=(h-text_h)/2:alpha='{alpha}'"
        )

    v_graph = ",".join(v_steps) + "[outv]"

    # Аудиограф: музыка (цикл, старт с первого бита, fade in/out, sidechaincompress) + loudnorm -15 LUFS
    fade_in = min(0.8, total_dur * 0.15)
    fade_out = min(1.2, total_dur * 0.2)
    fade_out_st = max(0.0, total_dur - fade_out)

    if music_path is not None:
        m_trim_start = max(0.0, music_start)
        m_prep = (
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"atrim=start={m_trim_start:.4f}:duration={total_dur:.4f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fade_in:.4f},afade=t=out:st={fade_out_st:.4f}:d={fade_out:.4f}"
        )
        if replace_audio_with_music:
            a_graph = f"{m_prep},loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]"
        elif duck_music and base_info.has_audio:
            a_graph = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS,asplit=2[voice_main][voice_sc];"
                f"{m_prep},volume=0.38[music_pre];"
                f"[music_pre][voice_sc]sidechaincompress=threshold=0.025:ratio=6:attack=25:release=320[music_duck];"
                f"[voice_main][music_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]"
            )
        else:
            a_graph = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS[voice_main];"
                f"{m_prep},volume=0.35[music_pre];"
                f"[voice_main][music_pre]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]"
            )
    elif base_info.has_audio:
        a_graph = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS,"
            f"loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[outa]"
        )
    else:
        a_graph = f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS[outa]"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fc = f"{v_graph};\n{a_graph}"
    out_args = ["-map", "[outv]", "-map", "[outa]", *standard_encode_args(fps), str(output_path)]
    run_ffmpeg(in_args, out_args, filter_complex=fc, work_dir=work_dir, desc=f"финальный рендер {output_path.name}")
    return probe_media(output_path)


def _wrap_overlay_text(text: str, max_chars: int = 28) -> str:
    """Переносит длинный заголовок по словам для аккуратного отображения по центру кадра."""
    words = text.strip().split()
    if not words:
        return ""
    lines: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for w in words:
        if cur and cur_len + 1 + len(w) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += len(w) + (1 if len(cur) > 1 else 0)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines[:4])


def shift_words(words: Sequence[WordTiming], offset: float, clip_start: float = 0.0, clip_end: float = 1e9) -> List[WordTiming]:
    """Фильтрует слова в окне [clip_start, clip_end] и сдвигает их тайминги на offset."""
    result: List[WordTiming] = []
    for w in words:
        if w.end <= clip_start or w.start >= clip_end:
            continue
        s = max(0.0, max(w.start, clip_start) + offset)
        e = max(s + 0.04, min(w.end, clip_end) + offset)
        result.append(WordTiming(word=w.word, start=s, end=e, probability=w.probability))
    return result


def _group_words(words: Sequence[WordTiming], max_words: int, max_chars: int, max_gap: float = 0.65) -> List[List[WordTiming]]:
    """Группирует слова в фразы для субтитров с учётом пауз и знаков конца предложения."""
    groups: List[List[WordTiming]] = []
    cur: List[WordTiming] = []
    for w in words:
        token = w.word.strip()
        if not token:
            continue
        if cur:
            gap = w.start - cur[-1].end
            cur_chars = sum(len(x.word.strip()) for x in cur) + len(cur)
            prev_end_punct = bool(re.search(r"[.!?…][»\"')]*$", cur[-1].word.strip()))
            if len(cur) >= max_words or cur_chars + len(token) > max_chars or gap > max_gap or prev_end_punct:
                groups.append(cur)
                cur = []
        cur.append(WordTiming(word=token, start=w.start, end=max(w.start + 0.05, w.end), probability=w.probability))
    if cur:
        groups.append(cur)
    return groups


def _fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_part = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_part:03d}"


def _fmt_ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h, rem = divmod(cs, 36_0000)
    m, rem = divmod(rem, 6000)
    s, cs_part = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs_part:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def write_srt(words: Sequence[WordTiming], srt_path: Path, style: str = "classic") -> Path:
    """Генерирует и сохраняет файл субтитров .srt рядом с видео."""
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    max_w = 4 if style == "shorts" else 8
    max_c = 28 if style == "shorts" else 46
    groups = _group_words(words, max_words=max_w, max_chars=max_c)

    blocks: List[str] = []
    for idx, grp in enumerate(groups, start=1):
        start_s = _fmt_srt_time(grp[0].start)
        end_s = _fmt_srt_time(grp[-1].end)
        line = " ".join(w.word for w in grp)
        if style == "shorts":
            line = line.upper()
        blocks.append(f"{idx}\n{start_s} --> {end_s}\n{line}\n")

    srt_path.write_text("\n".join(blocks), encoding="utf-8")
    return srt_path


def write_ass(words: Sequence[WordTiming], ass_path: Path, width: int, height: int, style: str = "classic") -> Path:
    """
    Генерирует ASS-субтитры (DejaVu Sans Bold):
    - classic: внизу, белые с чёрной обводкой;
    - shorts: крупные по центру, 3–4 слова, ВЕРХНИЙ РЕГИСТР, активное слово подсвечено жёлтым.
    """
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    if style == "shorts":
        fontsize = max(36, int(round(min(width, height) * 0.068)))
        alignment = 5  # Строго по центру кадра
        margin_v = int(round(height * 0.05))
        outline = max(3, int(round(fontsize * 0.075)))
        groups = _group_words(words, max_words=4, max_chars=26)
    else:
        fontsize = max(24, int(round(min(width, height) * 0.044)))
        alignment = 2  # Внизу по центру
        margin_v = int(round(height * 0.065))
        outline = max(2, int(round(fontsize * 0.065)))
        groups = _group_words(words, max_words=8, max_chars=46)

    margin_lr = int(round(width * 0.06))
    font_family = get_ass_font_family(find_font_bold()[0])
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_family},{fontsize},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1,{alignment},{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: List[str] = []
    if style == "shorts":
        for grp in groups:
            upper_tokens = [_escape_ass_text(w.word.upper()) for w in grp]
            for i, w in enumerate(grp):
                ev_start = w.start
                if i + 1 < len(grp):
                    ev_end = max(ev_start + 0.04, min(grp[i + 1].start, w.end + 0.25))
                else:
                    ev_end = max(ev_start + 0.08, w.end)
                rendered = [
                    f"{{\\c&H00FFFF&}}{tok}{{\\c&HFFFFFF&}}" if j == i else tok
                    for j, tok in enumerate(upper_tokens)
                ]
                events.append(
                    f"Dialogue: 0,{_fmt_ass_time(ev_start)},{_fmt_ass_time(ev_end)},Default,,0,0,0,,{' '.join(rendered)}"
                )
    else:
        for grp in groups:
            ev_start = grp[0].start
            ev_end = max(ev_start + 0.1, grp[-1].end)
            text = " ".join(_escape_ass_text(w.word) for w in grp)
            events.append(
                f"Dialogue: 0,{_fmt_ass_time(ev_start)},{_fmt_ass_time(ev_end)},Default,,0,0,0,,{text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def save_json_report(video_path: Path, report: Dict[str, Any]) -> Path:
    """Сохраняет JSON-отчёт о принятых решениях рядом с готовым видеофайлом."""
    report_path = video_path.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def word_timings_to_dicts(words: Sequence[WordTiming]) -> List[Dict[str, Any]]:
    """Сериализует список WordTiming в список словарей для JSON."""
    return [asdict(w) for w in words]
