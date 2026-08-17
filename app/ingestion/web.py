"""Скачивание веб-страницы для добавления в базу знаний.

Модуль отвечает только за сетевую часть: получить HTML и сохранить его во
временный файл. Разбор разметки, выделение заголовков и таблиц выполняет
Docling — тот же конвейер, что и для обычных документов.

Сначала выполняется прямое соединение; если оно не удалось (сеть, DNS или
блокирующий ответ сайта), запрос повторяется через прокси. Так обычные сайты
грузятся напрямую и быстрее, а заблокированные напрямую домены — через прокси.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

# Правдоподобный User-Agent: часть сайтов отклоняет запросы без него.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _USER_AGENT, "Accept-Language": "ru,en;q=0.8"}
# Коды, при которых другой маршрут (прокси) может помочь: блокировка по IP.
_RETRIABLE_STATUS = frozenset({403, 429, 451})
# Явно локальные адреса не загружаем (базовая защита от обращения внутрь сети).
_BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


class WebFetchError(Exception):
    """Ошибка загрузки веб-страницы с текстом, пригодным для показа пользователю."""


def normalize_url(url: str) -> str:
    """Проверяет и нормализует ссылку.

    :param url: Исходная строка со ссылкой.
    :return: Нормализованный URL без пробелов по краям.
    :raises WebFetchError: Если схема не http/https или адрес локальный/некорректный.
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise WebFetchError("Поддерживаются только ссылки, начинающиеся с http:// или https://.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise WebFetchError("Не удалось разобрать адрес страницы.")
    if host in _BLOCKED_HOSTS or host.endswith(".local"):
        raise WebFetchError("Загрузка локальных адресов запрещена.")
    return url


async def download_page(
    url: str,
    proxy_url: str,
    timeout: float,
    max_bytes: int,
) -> tuple[Path, int]:
    """Скачивает страницу и сохраняет её во временный HTML-файл.

    Файл нужен потому, что Docling принимает путь к документу, а не поток байтов.
    Удалить его должен вызывающий код после обработки.

    :param url: Адрес страницы.
    :param proxy_url: Резервный прокси: используется, если прямое соединение не
        удалось. Пустая строка — только прямое соединение.
    :param timeout: Таймаут ожидания ответа в секундах.
    :param max_bytes: Максимальный размер загружаемой страницы в байтах.
    :return: Пара «путь к временному файлу, размер страницы в байтах».
    :raises WebFetchError: Если страница недоступна, не является HTML или слишком велика.
    """
    url = normalize_url(url)
    response = await _get_with_fallback(url, proxy_url, timeout)

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        raise WebFetchError(
            f"Страница имеет неподдерживаемый тип ({content_type or 'неизвестно'}). "
            f"Ожидается HTML-страница."
        )
    if len(response.content) > max_bytes:
        raise WebFetchError("Страница слишком большая для обработки.")

    # delete=False: файл закрывается сразу, а читает его затем Docling по пути.
    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=".html", delete=False
    ) as temp_file:
        temp_file.write(response.content)
        temp_path = Path(temp_file.name)

    logger.info("Страница %s загружена, размер: %s байт", url, len(response.content))
    return temp_path, len(response.content)


async def _get_with_fallback(url: str, proxy_url: str, timeout: float) -> httpx.Response:
    """Загружает страницу сначала напрямую, затем — через прокси при неудаче.

    Прокси задействуется при сетевой ошибке (недоступность, DNS, таймаут) или при
    блокирующем ответе сайта (коды 403/429/451), когда другой IP может помочь.

    :param url: Проверенный адрес страницы.
    :param proxy_url: Резервный прокси (пустая строка — только прямое соединение).
    :param timeout: Таймаут ожидания ответа в секундах.
    :return: Успешный HTTP-ответ.
    :raises WebFetchError: Если страница недоступна ни напрямую, ни через прокси.
    """
    # Список попыток: сначала напрямую, затем через прокси (если он задан).
    attempts = [("", "напрямую")]
    if proxy_url:
        attempts.append((proxy_url, "через прокси"))

    for index, (proxy, label) in enumerate(attempts):
        is_last = index == len(attempts) - 1
        try:
            async with httpx.AsyncClient(
                proxy=proxy or None,
                trust_env=False,
                timeout=timeout,
                follow_redirects=True,
                headers=_HEADERS,
            ) as client:
                response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            if code in _RETRIABLE_STATUS and not is_last:
                logger.info("Доступ %s к %s дал код %s, пробуем через прокси", label, url, code)
                continue
            logger.warning("Страница %s вернула код %s (%s)", url, code, label)
            raise WebFetchError(
                f"Страница вернула ошибку (код {code}). "
                f"Возможно, сайт блокирует автоматическую загрузку."
            ) from error
        except httpx.HTTPError as error:
            if not is_last:
                logger.info("Доступ %s к %s не удался (%s), пробуем через прокси",
                            label, url, type(error).__name__)
                continue
            logger.error("Не удалось загрузить страницу %s (%s): %s",
                         url, label, type(error).__name__)
            raise WebFetchError(
                "Не удалось загрузить страницу. Проверьте ссылку, сеть и настройки прокси."
            ) from error

        if index > 0:
            logger.info("Страница %s загружена через прокси (прямой доступ не сработал)", url)
        return response

    # Недостижимо: последняя попытка всегда возвращает ответ или бросает исключение.
    raise WebFetchError("Не удалось загрузить страницу.")
