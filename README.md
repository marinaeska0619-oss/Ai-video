# AI Montage — консольный ИИ-видеоредактор на базе FFmpeg

**AI Montage** — лёгкое консольное приложение на Python 3.10+ для автоматического видеомонтажа в четырёх независимых режимах (`assemble`, `highlights`, `clean`, `generate`). Программа работает на обычном CPU, укладывается в **1 ГБ RAM**, не требует `torch` или `moviepy`, использует графы фильтров FFmpeg (`-filter_complex_script`), распознавание речи `faster-whisper`, синтез речи `edge-tts` и компьютерное зрение `OpenCV`.

---

## Быстрый запуск на Windows и автосборка в `.exe`

Если у вас Windows 10/11, достаточно установить **Python 3.10+** с [python.org](https://www.python.org/downloads/) (при установке отметьте галочку **`Add python.exe to PATH`**). Устанавливать FFmpeg вручную не нужно — скрипты скачают портативный FFmpeg автоматически.

### Вариант 1. Мгновенный запуск без сборки `.exe`
Дважды кликните по файлу **`run_windows.bat`**. При первом старте он сам:
1. Создаст виртуальное окружение `.venv` и установит все библиотеки;
2. Автоматически скачает портативные `ffmpeg.exe` и `ffprobe.exe` в папку `bin\`;
3. Откроет **пошаговое интерактивное меню** на русском языке (в него можно просто перетаскивать видео и папки мышкой).

### Вариант 2. Автобилдер автономного `montage.exe`
Чтобы собрать полноценную переносимую программу **`.exe`** (которая работает вообще без установленного Python и FFmpeg на других ПК):

1. Дважды кликните по **`build_exe.bat`** (или запустите в терминале `python build_exe.py`).
2. Автобилдер создаст чистое окружение `.venv_build`, скачает портативный `ffmpeg.exe` + `ffprobe.exe`, кириллический шрифт `DejaVuSans-Bold.ttf`, упакует модели VAD, каскады лиц OpenCV и SSL-сертификаты через PyInstaller.
3. По завершении вы получите:
   - **`dist\montage\montage.exe`** — готовый исполняемый файл с мгновенным стартом (плюс ярлык `Запустить_AI_Montage.bat` и памятку команд);
   - **`dist\AI-Montage-windows-amd64.zip`** — готовый портативный архив для переноса на любой ПК.

Если нужен **один монолитный `.exe`-файл** (всё внутри одного файла `dist\montage.exe`):
```bat
build_exe.bat --onefile
```

Запуск собранного `.exe`:
- **Двойной клик по `montage.exe`** — открывает пошаговое интерактивное меню выбора режима (`1..4`).
- **Через командную строку / PowerShell** — все подкоманды работают напрямую:
  ```powershell
  .\dist\montage\montage.exe assemble .\clips -o promo.mp4 --smart --transition random
  .\dist\montage\montage.exe clean video.mp4 -o clean.mp4 --remove-fillers
  ```

---

## Классическая установка (Linux / macOS / Windows из терминала)

### 1. Системные зависимости (FFmpeg и шрифт DejaVu Sans Bold)

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install -y ffmpeg fonts-dejavu-core
```

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Windows (winget):**
```powershell
winget install Gyan.FFmpeg
```

### 2. Python-пакеты (Python 3.10+)

```bash
pip install faster-whisper edge-tts "opencv-python<5" numpy pillow
```
Или через `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Необязательный LLM (любой OpenAI-совместимый API)

По умолчанию приложение полностью работает **без API-ключей** на встроенных математических и лингвистических эвристиках. При желании подключить внешнюю LLM (OpenAI, OpenRouter, Groq, локальный Ollama/vLLM) задайте переменные окружения:

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # необязательно
export OPENAI_MODEL="gpt-4o-mini"                   # необязательно
```

---

## Структура проекта

```text
ai_montage/
  montage.py             — единая точка входа CLI + пошаговое меню (--menu)
  build_exe.py           — кроссплатформенный автобилдер автономного .exe (PyInstaller + FFmpeg)
  build_exe.bat          — сборка montage.exe на Windows в один клик
  run_windows.bat        — быстрый запуск на Windows в один клик (автоустановка venv + FFmpeg)
  aimontage/
    utils.py             — обёртки FFmpeg/ffprobe, нормализация клипов, переходы, титры, SRT/ASS
    speech.py            — transcribe() с кэшем по SHA-256 файла, tts() с повторами и пунктуацией
    analysis.py          — профиль кадров, лучший фрагмент, детект битов, центр лица (Haar)
    llm.py               — chat_json() с безопасным фолбэком None
    assemble.py          — Режим 1: автосклейка видео и фото под музыку и хронометраж
    highlights.py        — Режим 2: поиск и нарезка лучших моментов из длинных видео
    clean.py             — Режим 3: вырезка пауз и слов-паразитов + субтитры
    generate.py          — Режим 4: генерация ролика по теме/сценарию с TTS и процедурным фоном
  demo/
    make_demo.py         — автогенерация тестовых материалов и сквозная проверка всех 4 режимов
  requirements.txt
  README.md
```

---

## Примеры команд для каждого режима

### Режим 1: `assemble` — автосклейка видео и фото

Умная сборка папки с исходниками под музыку с синхронизацией по битам, титром и аутро на 30 секунд:
```bash
python montage.py assemble ./raw_clips \
  --music ./music/track.mp3 \
  --beat-sync \
  --smart \
  --target 30 \
  --title "Летнее путешествие" \
  --outro "До новых встреч!" \
  --transition random \
  -o travel_edit.mp4
```

Вертикальный ролик 9:16 из списка видео и фотографий с вписыванием кадра на размытый фон:
```bash
python montage.py assemble clip1.mov photo1.jpg clip2.mp4 photo2.png \
  --aspect 9:16 \
  --height 1080 \
  --fit fit \
  --clip-len 4.5 \
  --photo-len 3.5 \
  --transition dissolve \
  -o vertical_story.mp4
```

Быстрая склейка клипов в случайном порядке с отключением оригинального звука и фоновой музыкой:
```bash
python montage.py assemble ./footage \
  --order random \
  --mute-clips \
  --music ./bgm.mp3 \
  --transition slideleft \
  --height 720 \
  -o montage_720p.mp4
```

---

### Режим 2: `highlights` — нарезка лучших моментов

Нарезка 5 вертикальных Shorts-клипов с кадрированием по лицу, динамическими субтитрами и заголовком-крючком:
```bash
python montage.py highlights podcast.mp4 \
  --count 5 \
  --min-len 18 \
  --max-len 55 \
  --vertical \
  --captions \
  --language ru \
  -o ./shorts_clips
```

Поиск хайлайтов по ключевым словам в записи лекции со сборкой единого шоурила (`--reel`):
```bash
python montage.py highlights lecture_stream.mkv \
  --count 4 \
  --keywords "архитектура,производительность,главный вывод" \
  --captions \
  --reel \
  --transition circleopen \
  -o ./lecture_best
```

Горизонтальная нарезка лучших фрагментов 16:9 в 720p без вшивания субтитров в кадр (`.srt`, `highlights.json` и `highlights.md` сохраняются автоматически):
```bash
python montage.py highlights interview.mp4 \
  --count 3 \
  --min-len 20 \
  --max-len 45 \
  --aspect 16:9 \
  --height 720 \
  -o ./interview_highlights
```

---

### Режим 3: `clean` — чистка речи + субтитры

Автоматическое удаление пауз, вырезка слов-паразитов (`ээ`, `эм`, `хм`, `um`, `uh`), маскировка склеек укрупнением (`--punch-in`) и классические субтитры:
```bash
python montage.py clean talking_head.mp4 \
  --remove-fillers \
  --min-silence 0.4 \
  --pad 0.12 \
  --punch-in 0.08 \
  --caption-style classic \
  -o clean_talking_head.mp4
```

Динамичная очистка вертикального разговорного ролика с яркими субтитрами `shorts` по центру и жёлтой подсветкой текущего слова:
```bash
python montage.py clean reel_raw.mov \
  --aspect 9:16 \
  --remove-fillers \
  --min-silence 0.35 \
  --caption-style shorts \
  --language ru \
  -o reel_clean.mp4
```

Чистка пауз с ручным порогом тишины `-38 дБ` и сохранением только внешнего `.srt` без вшивания текста в видеопоток:
```bash
python montage.py clean webinar.mp4 \
  --threshold -38 \
  --no-burn \
  -o webinar_trimmed.mp4
```

---

### Режим 4: `generate` — генеративный ролик с озвучкой

Генерация вертикального ролика по теме с автоматическим сценарием, озвучкой `edge-tts`, процедурным фоном Pillow и фоновой музыкой:
```bash
python montage.py generate \
  --topic "Как устроены квантовые компьютеры" \
  --scenes 5 \
  --aspect 9:16 \
  --style shorts \
  --music ./ambient.mp3 \
  -o quantum_shorts.mp4
```

Создание горизонтального ролика 16:9 по готовому файлу сценария (сцены разделены пустой строкой) и папке иллюстраций:
```bash
python montage.py generate \
  --script ./my_script.txt \
  --images ./slides_folder \
  --aspect 16:9 \
  --style classic \
  --transition zoomin \
  -o presentation_video.mp4
```

Генерация англоязычного ролика 4:5 с явным выбором голоса диктора:
```bash
python montage.py generate \
  --topic "5 Habits of Productive Engineers" \
  --scenes 5 \
  --voice en-US-GuyNeural \
  --aspect 4:5 \
  --height 1080 \
  -o habits_4x5.mp4
```

---

## Быстрая самопроверка (демо всех 4 режимов)

Скрипт `demo/make_demo.py` автоматически создаёт синтетические видео (`testsrc2`, `mandelbrot`, ролик с телефонным поворотом `rotation=90`), ударный трек 120 BPM и учебную лекцию с паузами и словами-паразитами «эээ», после чего последовательно проверяет все четыре режима:

```bash
python demo/make_demo.py
```
