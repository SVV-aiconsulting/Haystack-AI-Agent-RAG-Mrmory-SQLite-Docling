"""Загрузка и валидация настроек приложения из файла .env.

Модуль отвечает только за чтение конфигурации и не содержит бизнес-логики.
Точка входа — функция :func:`load_settings`, возвращающая объект :class:`Settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта: на два уровня выше текущего файла (app/config.py -> проект).
BASE_DIR = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    """Ошибка конфигурации: отсутствует или некорректно задан параметр в .env."""


@dataclass(frozen=True)
class LLMModel:
    """Описание доступной пользователю модели LLM.

    :param model_id: Идентификатор модели для OpenAI API, например ``gpt-4o-mini``.
    :param title: Человекочитаемое название, отображаемое на кнопке в боте.
    """

    model_id: str
    title: str


@dataclass(frozen=True)
class Settings:
    """Все настройки приложения, собранные из переменных окружения.

    :param telegram_token: Токен Telegram-бота.
    :param telegram_proxy: URL прокси для Telegram API (пустая строка — без прокси).
    :param openai_api_key: Ключ доступа к OpenAI API.
    :param openai_base_url: Базовый URL API (позволяет использовать совместимые сервисы).
    :param openai_proxy: URL прокси для OpenAI API (пустая строка — без прокси).
    :param models: Список моделей, доступных пользователю для выбора.
    :param system_prompt: Системная инструкция, добавляемая в начало каждого запроса.
    :param max_history_messages: Сколько последних сообщений диалога передавать в LLM.
    :param max_user_message_length: Максимальная длина сообщения пользователя в символах.
    :param request_timeout: Таймаут ожидания ответа от LLM в секундах.
    :param database_path: Путь к файлу базы данных SQLite.
    :param log_level: Уровень логирования (DEBUG, INFO, WARNING, ERROR).
    :param pinecone_api_key: Ключ доступа к Pinecone.
    :param pinecone_index: Имя индекса Pinecone с базой знаний.
    :param pinecone_proxy: URL прокси для Pinecone (пустая строка — без прокси).
    :param pinecone_namespace: Пространство имён внутри индекса (пусто — по умолчанию).
    :param embedding_model: Модель OpenAI для построения эмбеддингов.
    :param embedding_dimensions: Ожидаемая размерность векторов эмбеддинга.
    :param rag_top_k: Сколько ближайших фрагментов запрашивать из базы знаний.
    :param rag_score_threshold: Порог близости, ниже которого фрагмент считается нерелевантным.
    :param knowledge_dir: Папка с исходными документами для наполнения базы знаний.
    :param registry_path: Путь к устаревшему JSON-реестру документов. Используется
        только один раз — для переноса записей в таблицу ``documents`` базы данных.
    :param admin_ids: Telegram ID, которым разрешено управлять базой знаний.
        Пустое множество — управление разрешено всем пользователям.
    :param max_document_size_mb: Максимальный размер загружаемого через бота файла в МБ.
    :param url_fetch_proxy: Резервный прокси для загрузки веб-страниц — используется,
        если прямое соединение не удалось (пусто — только прямое соединение).
    :param docling_do_ocr: Распознавать ли текст на сканах и изображениях. Включено
        по умолчанию: без него не читаются сканированные PDF и картинки. Разбор
        документов при этом заметно медленнее.
    :param docling_ocr_langs: Языки распознавания текста. По умолчанию ``eslav``
        (восточнославянские: русский, украинский, белорусский плюс латиница и
        цифры) — под русскоязычные документы. Латинская модель ``chinese`` кириллицу
        не читает и превращает русский текст в бессмыслицу.
    :param docling_artifacts_path: Папка с заранее скачанными моделями Docling.
        Пусто — модели загружаются автоматически при первом запуске.
    :param docling_max_concurrent: Сколько документов разбирать одновременно.
        Разбор нагружает процессор, поэтому по умолчанию — один за раз.
    :param chunk_max_tokens: Максимальный размер фрагмента документа в токенах.
    :param agent_max_steps: Предел числа шагов агента за один вопрос — страховка
        от зацикливания на вызовах инструментов.
    :param summary_max_chars: Сколько символов начала документа передавать модели
        при построении краткого резюме.
    """

    telegram_token: str
    telegram_proxy: str
    openai_api_key: str
    openai_base_url: str
    openai_proxy: str
    models: list[LLMModel] = field(default_factory=list)
    system_prompt: str = "Ты полезный ассистент. Отвечай кратко и по существу."
    max_history_messages: int = 20
    max_user_message_length: int = 4000
    request_timeout: float = 60.0
    database_path: Path = BASE_DIR / "data" / "bot.db"
    log_level: str = "INFO"
    pinecone_api_key: str = ""
    pinecone_index: str = ""
    pinecone_proxy: str = ""
    pinecone_namespace: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    rag_top_k: int = 4
    rag_score_threshold: float = 0.35
    knowledge_dir: Path = BASE_DIR / "data" / "knowledge"
    registry_path: Path = BASE_DIR / "data" / "knowledge_registry.json"
    admin_ids: frozenset[int] = frozenset()
    max_document_size_mb: int = 20
    url_fetch_proxy: str = ""
    docling_do_ocr: bool = True
    docling_ocr_langs: tuple[str, ...] = ("eslav",)
    docling_artifacts_path: Path | None = None
    docling_max_concurrent: int = 1
    chunk_max_tokens: int = 512
    agent_max_steps: int = 5
    summary_max_chars: int = 12000

    def is_admin(self, telegram_id: int) -> bool:
        """Проверяет, разрешено ли пользователю управлять базой знаний.

        Если список администраторов пуст, управление разрешено всем.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: ``True``, если пользователь вправе загружать и удалять документы.
        """
        return not self.admin_ids or telegram_id in self.admin_ids

    @property
    def openai_http_client_kwargs(self) -> dict[str, object]:
        """Настройки HTTP-клиента для компонентов OpenAI в пайплайнах Haystack.

        ``trust_env=False`` означает, что маршрут определяется только файлом .env:
        системные переменные HTTP_PROXY/HTTPS_PROXY поведение не меняют.

        :return: Словарь аргументов для ``httpx.Client`` / ``httpx.AsyncClient``.
        """
        return {"proxy": self.openai_proxy or None, "trust_env": False}

    @property
    def default_model_id(self) -> str:
        """Идентификатор модели, назначаемой новому пользователю по умолчанию."""
        return self.models[0].model_id

    def find_model(self, model_id: str) -> LLMModel | None:
        """Находит модель по идентификатору.

        :param model_id: Идентификатор искомой модели.
        :return: Объект модели или ``None``, если такой модели нет в конфигурации.
        """
        return next((model for model in self.models if model.model_id == model_id), None)


def _read_required(name: str) -> str:
    """Читает обязательную переменную окружения.

    :param name: Имя переменной.
    :return: Значение переменной без пробелов по краям.
    :raises ConfigError: Если переменная не задана или пуста.
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"В файле .env не задан обязательный параметр {name}. "
            f"Скопируйте .env.example в .env и заполните значения."
        )
    return value


def _read_int(name: str, default: int, minimum: int) -> int:
    """Читает целочисленную переменную окружения с проверкой нижней границы.

    :param name: Имя переменной.
    :param default: Значение по умолчанию, если переменная не задана.
    :param minimum: Минимально допустимое значение.
    :return: Прочитанное или значение по умолчанию.
    :raises ConfigError: Если значение не число или меньше допустимого минимума.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"Параметр {name} должен быть целым числом, получено: {raw!r}") from error
    if value < minimum:
        raise ConfigError(f"Параметр {name} не может быть меньше {minimum}, получено: {value}")
    return value


def _read_float(name: str, default: float, minimum: float, maximum: float) -> float:
    """Читает вещественную переменную окружения с проверкой диапазона.

    :param name: Имя переменной.
    :param default: Значение по умолчанию, если переменная не задана.
    :param minimum: Минимально допустимое значение включительно.
    :param maximum: Максимально допустимое значение включительно.
    :return: Прочитанное или значение по умолчанию.
    :raises ConfigError: Если значение не число или выходит за пределы диапазона.
    """
    raw = os.getenv(name, "").strip().replace(",", ".")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigError(f"Параметр {name} должен быть числом, получено: {raw!r}") from error
    if not minimum <= value <= maximum:
        raise ConfigError(
            f"Параметр {name} должен быть в диапазоне от {minimum} до {maximum}, получено: {value}"
        )
    return value


def _parse_ocr_langs(raw_langs: str) -> tuple[str, ...]:
    """Разбирает список языков распознавания из строки конфигурации.

    :param raw_langs: Коды языков через запятую (пусто — значение по умолчанию).
    :return: Кортеж кодов языков. Пустой ввод даёт ``("eslav",)`` — русский.
    """
    langs = tuple(item.strip() for item in raw_langs.split(",") if item.strip())
    return langs or ("eslav",)


def _read_bool(name: str, default: bool) -> bool:
    """Читает логическую переменную окружения.

    Истиной считаются значения ``1``, ``true``, ``yes``, ``on`` в любом регистре.

    :param name: Имя переменной.
    :param default: Значение по умолчанию, если переменная не задана.
    :return: Прочитанное или значение по умолчанию.
    :raises ConfigError: Если значение не распознано как логическое.
    """
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(
        f"Параметр {name} должен быть true или false, получено: {raw!r}"
    )


def _parse_models(raw_models: str) -> list[LLMModel]:
    """Разбирает список моделей из строки конфигурации.

    Формат: ``id|Название`` через запятую. Название необязательно —
    если его нет, на кнопке будет показан идентификатор модели.
    Пример: ``gpt-4o-mini|GPT-4o mini, gpt-4o|GPT-4o``.

    :param raw_models: Исходная строка из переменной OPENAI_MODELS.
    :return: Список моделей в порядке их объявления.
    :raises ConfigError: Если список пуст или содержит дубликаты.
    """
    models: list[LLMModel] = []
    seen_ids: set[str] = set()

    for item in raw_models.split(","):
        item = item.strip()
        if not item:
            continue
        model_id, _, title = item.partition("|")
        model_id = model_id.strip()
        title = title.strip() or model_id
        if not model_id:
            continue
        if model_id in seen_ids:
            raise ConfigError(f"Модель {model_id!r} указана в OPENAI_MODELS более одного раза.")
        seen_ids.add(model_id)
        models.append(LLMModel(model_id=model_id, title=title))

    if not models:
        raise ConfigError(
            "В параметре OPENAI_MODELS не найдено ни одной модели. "
            "Укажите хотя бы одну в формате: gpt-4o-mini|GPT-4o mini"
        )
    return models


def load_settings(env_file: Path | None = None) -> Settings:
    """Загружает настройки из .env и проверяет их корректность.

    :param env_file: Путь к файлу .env. По умолчанию используется файл в корне проекта.
    :return: Заполненный объект настроек.
    :raises ConfigError: Если обязательные параметры отсутствуют или некорректны.
    """
    # override=True: файл .env важнее системных переменных окружения. Иначе
    # случайно заданная в системе переменная молча перекрыла бы настройку из
    # файла, и причину неверного поведения пришлось бы искать очень долго.
    load_dotenv(env_file or BASE_DIR / ".env", override=True)

    database_path = _resolve_path(os.getenv("DATABASE_PATH", ""), BASE_DIR / "data" / "bot.db")
    knowledge_dir = _resolve_path(os.getenv("KNOWLEDGE_DIR", ""), BASE_DIR / "data" / "knowledge")
    registry_path = _resolve_path(
        os.getenv("REGISTRY_PATH", ""), BASE_DIR / "data" / "knowledge_registry.json"
    )

    raw_artifacts = os.getenv("DOCLING_ARTIFACTS_PATH", "").strip()
    artifacts_path = _resolve_path(raw_artifacts, BASE_DIR) if raw_artifacts else None
    if artifacts_path is not None and not artifacts_path.is_dir():
        raise ConfigError(
            f"Папка с моделями Docling не найдена: {artifacts_path}. Скачайте модели "
            f"командой python scripts/prefetch_models.py или очистите DOCLING_ARTIFACTS_PATH."
        )

    return Settings(
        telegram_token=_read_required("TELEGRAM_BOT_TOKEN"),
        telegram_proxy=os.getenv("TELEGRAM_PROXY_URL", "").strip(),
        openai_api_key=_read_required("OPENAI_API_KEY"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1",
        openai_proxy=os.getenv("OPENAI_PROXY_URL", "").strip(),
        models=_parse_models(_read_required("OPENAI_MODELS")),
        system_prompt=os.getenv("SYSTEM_PROMPT", "").strip()
        or "Ты полезный ассистент. Отвечай кратко и по существу.",
        max_history_messages=_read_int("MAX_HISTORY_MESSAGES", default=20, minimum=2),
        max_user_message_length=_read_int("MAX_USER_MESSAGE_LENGTH", default=4000, minimum=100),
        request_timeout=float(_read_int("REQUEST_TIMEOUT", default=60, minimum=5)),
        database_path=database_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        pinecone_api_key=_read_required("PINECONE_API_KEY"),
        pinecone_index=_read_required("PINECONE_INDEX"),
        pinecone_proxy=os.getenv("PINECONE_PROXY_URL", "").strip(),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or "text-embedding-3-small",
        embedding_dimensions=_read_int("EMBEDDING_DIMENSIONS", default=1536, minimum=1),
        rag_top_k=_read_int("RAG_TOP_K", default=4, minimum=1),
        rag_score_threshold=_read_float("RAG_SCORE_THRESHOLD", default=0.35, minimum=0.0, maximum=1.0),
        knowledge_dir=knowledge_dir,
        registry_path=registry_path,
        admin_ids=_parse_admin_ids(os.getenv("ADMIN_IDS", "")),
        max_document_size_mb=_read_int("MAX_DOCUMENT_SIZE_MB", default=20, minimum=1),
        url_fetch_proxy=os.getenv("URL_FETCH_PROXY", "").strip(),
        docling_do_ocr=_read_bool("DOCLING_DO_OCR", default=True),
        docling_ocr_langs=_parse_ocr_langs(os.getenv("DOCLING_OCR_LANGS", "")),
        docling_artifacts_path=artifacts_path,
        docling_max_concurrent=_read_int("DOCLING_MAX_CONCURRENT", default=1, minimum=1),
        chunk_max_tokens=_read_int("CHUNK_MAX_TOKENS", default=512, minimum=64),
        agent_max_steps=_read_int("AGENT_MAX_STEPS", default=5, minimum=1),
        summary_max_chars=_read_int("SUMMARY_MAX_CHARS", default=12000, minimum=500),
    )


def _parse_admin_ids(raw_ids: str) -> frozenset[int]:
    """Разбирает список Telegram ID администраторов из строки конфигурации.

    :param raw_ids: Идентификаторы через запятую. Пустая строка — админов нет.
    :return: Множество идентификаторов.
    :raises ConfigError: Если значение содержит не число.
    """
    ids: set[int] = set()
    for item in raw_ids.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            ids.add(int(item))
        except ValueError as error:
            raise ConfigError(
                f"Параметр ADMIN_IDS должен содержать Telegram ID через запятую, "
                f"получено некорректное значение: {item!r}"
            ) from error
    return frozenset(ids)


def _resolve_path(raw_value: str, default: Path) -> Path:
    """Превращает путь из конфигурации в абсолютный относительно корня проекта.

    :param raw_value: Значение пути из переменной окружения (может быть пустым).
    :param default: Путь по умолчанию, если значение не задано.
    :return: Абсолютный путь.
    """
    path = Path(raw_value.strip()) if raw_value.strip() else default
    return path if path.is_absolute() else BASE_DIR / path
