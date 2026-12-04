"""Необязательный клиент OpenAI-совместимого LLM с безопасным фолбэком None."""

from __future__ import annotations

import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

from .utils import get_resource_roots, log_info, log_warn

PROMPT_1_ASSEMBLE_ORDER = (
    "Ты — опытный режиссёр монтажа. Получив список медиафайлов с метаданными, "
    "верни строго JSON-объект {\"order\": [индексы...], \"reason\": \"краткое обоснование\"} "
    "с оптимальным порядком кадров для динамичного ролика."
)

PROMPT_2_HIGHLIGHTS = (
    "Ты — продюсер вирусных Shorts/Reels. Из предложенных кандидатов выбери самые яркие, "
    "самодостаточные фрагменты с законченной мыслью. Верни строго JSON-объект вида:\n"
    "{\"selected\": [{\"id\": <int>, \"score\": <float 0..10>, "
    "\"title\": \"Короткий заголовок-крючок (3-6 слов)\", "
    "\"reason\": \"Почему этот фрагмент цепляет зрителя\"}]}"
)

PROMPT_3_SCRIPT_GEN = (
    "Ты — сценарист коротких познавательных видеороликов. Напиши динамичный сценарий "
    "на заданную тему и язык темы. Верни строго JSON-объект вида:\n"
    "{\"title\": \"Название ролика\", \"scenes\": ["
    "{\"title\": \"Короткий заголовок сцены\", \"text\": \"Текст дикторской озвучки (1-3 живых предложения).\"}"
    "]}"
)


_ENV_LOADED = False


def get_config_env_path() -> Path:
    """Возвращает путь к файлу aimontage.env рядом с montage.exe или в корне проекта."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "aimontage.env"
    return Path(__file__).resolve().parent.parent / "aimontage.env"


def _load_local_env() -> None:
    """Подгружает переменные OPENAI_* и AIMONTAGE_PROXY из aimontage.env / .env."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True

    allowed_keys = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "AIMONTAGE_PROXY")
    search_dirs = [Path.cwd(), *get_resource_roots()]
    for folder in search_dirs:
        for fname in ("aimontage.env", ".env"):
            env_file = folder / fname
            if not env_file.is_file():
                continue
            try:
                for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    k = key.strip()
                    v = val.strip().strip('"').strip("'")
                    if k in allowed_keys and v and not os.environ.get(k):
                        os.environ[k] = v
            except Exception:
                pass


def save_llm_config(api_key: str = "", base_url: str = "", model: str = "", proxy: str = "") -> Path:
    """Сохраняет настройки OpenAI-совместимого API и прокси в aimontage.env и применяет их."""
    _load_local_env()
    cfg_path = get_config_env_path()

    eff_key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    eff_url = base_url.strip() or os.environ.get("OPENAI_BASE_URL", "").strip()
    eff_model = model.strip() or os.environ.get("OPENAI_MODEL", "").strip()
    eff_proxy = proxy.strip() if proxy != "" else os.environ.get("AIMONTAGE_PROXY", "").strip()

    lines: List[str] = []
    if eff_key:
        lines.append(f"OPENAI_API_KEY={eff_key}")
        os.environ["OPENAI_API_KEY"] = eff_key
    if eff_url:
        lines.append(f"OPENAI_BASE_URL={eff_url}")
        os.environ["OPENAI_BASE_URL"] = eff_url
    if eff_model:
        lines.append(f"OPENAI_MODEL={eff_model}")
        os.environ["OPENAI_MODEL"] = eff_model
    if eff_proxy:
        lines.append(f"AIMONTAGE_PROXY={eff_proxy}")
        os.environ["AIMONTAGE_PROXY"] = eff_proxy

    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def is_llm_configured() -> bool:
    """Проверяет, задан ли API-ключ для вызова внешней языковой модели."""
    _load_local_env()
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


def _extract_json_payload(raw_text: str) -> Any:
    """Извлекает JSON-объект или массив из ответа модели (включая блоки ```json ... ```)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Пробуем найти внешние фигурные или квадратные скобки
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = cleaned.find(open_ch)
            end = cleaned.rfind(close_ch)
            if start != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
        raise


def chat_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    timeout: float = 45.0,
) -> Optional[Any]:
    """
    Отправляет запрос в OpenAI-совместимый /chat/completions и возвращает распарсенный JSON.
    При отсутствии OPENAI_API_KEY или любой сетевой/парсинговой ошибке возвращает None.
    """
    _load_local_env()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    endpoint = f"{base_url}/chat/completions"

    log_info(f"Запрос к LLM ({model})...")

    for use_json_mode in (True, False):
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if use_json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "AI-Montage/1.0",
            },
            method="POST",
        )
        try:
            proxy = os.environ.get("AIMONTAGE_PROXY", "").strip()
            resp_data = None
            for tls_12 in (False, True):
                ctx = ssl.create_default_context()
                ctx.options |= getattr(ssl, "OP_NO_TICKET", 0)
                if tls_12:
                    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                    ctx.maximum_version = ssl.TLSVersion.TLSv1_2
                handlers: List[Any] = [urllib.request.HTTPSHandler(context=ctx)]
                if proxy and proxy.lower().startswith(("http://", "https://")):
                    handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
                opener = urllib.request.build_opener(*handlers)
                try:
                    with opener.open(req, timeout=timeout) as resp:
                        resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    break
                except urllib.error.URLError as u_exc:
                    if not tls_12 and isinstance(getattr(u_exc, "reason", None), ssl.SSLError):
                        continue
                    raise
                except ssl.SSLError:
                    if not tls_12:
                        continue
                    raise
            if resp_data is None:
                return None
            content = resp_data["choices"][0]["message"]["content"]
            return _extract_json_payload(content)
        except urllib.error.HTTPError as exc:
            # Некоторые совместимые API не поддерживают response_format=json_object (HTTP 400)
            if use_json_mode and exc.code == 400:
                continue
            log_warn(f"LLM вернул HTTP {exc.code}; переключаемся на эвристики.")
            return None
        except Exception as exc:
            log_warn(f"Не удалось получить JSON от LLM ({exc}); переключаемся на эвристики.")
            return None

    return None
