"""Необязательный клиент OpenAI-совместимого LLM с безопасным фолбэком None."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from .utils import log_info, log_warn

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


def is_llm_configured() -> bool:
    """Проверяет, задан ли API-ключ для вызова внешней языковой модели."""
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
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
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
