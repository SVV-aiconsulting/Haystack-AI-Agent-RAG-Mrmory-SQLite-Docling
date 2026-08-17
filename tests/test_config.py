"""Тесты чтения и проверки настроек приложения."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import ConfigError, Settings, load_settings

# Минимальный набор обязательных параметров для успешной загрузки настроек.
_REQUIRED = """TELEGRAM_BOT_TOKEN=123456789:AAtest
OPENAI_API_KEY=sk-test
OPENAI_MODELS=gpt-4o-mini|Быстрая, gpt-4o|Умная
PINECONE_API_KEY=pc-test
PINECONE_INDEX=test-index
"""


def _write_env(tmp_path: Path, extra: str = "") -> Path:
    """Готовит файл .env для теста.

    :param tmp_path: Временная папка.
    :param extra: Дополнительные строки конфигурации.
    :return: Путь к созданному файлу.
    """
    env_file = tmp_path / ".env"
    env_file.write_text(_REQUIRED + extra, encoding="utf-8")
    return env_file


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Убирает переменные окружения, способные повлиять на результат теста."""
    for name in (
        "TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "OPENAI_MODELS",
        "PINECONE_API_KEY", "PINECONE_INDEX",
        "DOCLING_DO_OCR", "DOCLING_OCR_LANGS", "DOCLING_ARTIFACTS_PATH", "DOCLING_MAX_CONCURRENT",
        "CHUNK_MAX_TOKENS", "AGENT_MAX_STEPS", "SUMMARY_MAX_CHARS",
        "RAG_TOP_K", "RAG_SCORE_THRESHOLD", "ADMIN_IDS", "SYSTEM_PROMPT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_загружает_обязательные_параметры(tmp_path: Path) -> None:
    """Минимальный .env читается, модели разбираются по порядку."""
    settings = load_settings(_write_env(tmp_path))

    assert settings.telegram_token == "123456789:AAtest"
    assert [model.model_id for model in settings.models] == ["gpt-4o-mini", "gpt-4o"]
    assert settings.default_model_id == "gpt-4o-mini"
    assert settings.find_model("gpt-4o").title == "Умная"
    assert settings.find_model("нет-такой") is None


def test_распознавание_текста_включено_по_умолчанию(tmp_path: Path) -> None:
    """Без явного указания OCR работает: иначе не читались бы сканы и картинки."""
    assert load_settings(_write_env(tmp_path)).docling_do_ocr is True


def test_язык_ocr_по_умолчанию_русский(tmp_path: Path) -> None:
    """Без настройки распознаётся кириллица: китайская модель по умолчанию её портит."""
    assert load_settings(_write_env(tmp_path)).docling_ocr_langs == ("eslav",)


def test_язык_ocr_читается_из_настроек(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Языки распознавания задаются через запятую."""
    monkeypatch.setenv("DOCLING_OCR_LANGS", "eslav, latin")
    assert load_settings(_write_env(tmp_path)).docling_ocr_langs == ("eslav", "latin")


@pytest.mark.parametrize(
    ("value", "expected"),
    [("false", False), ("0", False), ("off", False), ("true", True), ("YES", True)],
)
def test_логический_параметр_понимает_разные_написания(
    tmp_path: Path, value: str, expected: bool
) -> None:
    """Логические параметры читаются в любом принятом написании."""
    settings = load_settings(_write_env(tmp_path, f"DOCLING_DO_OCR={value}\n"))
    assert settings.docling_do_ocr is expected


def test_непонятное_логическое_значение_отвергается(tmp_path: Path) -> None:
    """Опечатка в логическом параметре обнаруживается при запуске, а не в работе."""
    with pytest.raises(ConfigError, match="DOCLING_DO_OCR"):
        load_settings(_write_env(tmp_path, "DOCLING_DO_OCR=наверное\n"))


def test_отсутствие_обязательного_параметра_отвергается(tmp_path: Path) -> None:
    """Без ключа Pinecone приложение не стартует и объясняет причину."""
    env_file = tmp_path / ".env"
    env_file.write_text(_REQUIRED.replace("PINECONE_API_KEY=pc-test\n", ""), encoding="utf-8")

    with pytest.raises(ConfigError, match="PINECONE_API_KEY"):
        load_settings(env_file)


def test_папка_моделей_должна_существовать(tmp_path: Path) -> None:
    """Неверный путь к моделям Docling обнаруживается при запуске."""
    with pytest.raises(ConfigError, match="Docling"):
        load_settings(_write_env(tmp_path, "DOCLING_ARTIFACTS_PATH=нет/такой/папки\n"))


def test_список_администраторов_разбирается(tmp_path: Path) -> None:
    """Идентификаторы администраторов читаются через запятую."""
    settings = load_settings(_write_env(tmp_path, "ADMIN_IDS=111, 222\n"))

    assert settings.is_admin(111) is True
    assert settings.is_admin(333) is False


def test_пустой_список_администраторов_разрешает_всем(tmp_path: Path) -> None:
    """Если администраторы не заданы, управление базой знаний доступно любому."""
    assert load_settings(_write_env(tmp_path)).is_admin(999) is True


def test_настройки_прокси_передаются_компонентам_openai() -> None:
    """Прокси и запрет на системные переменные попадают в HTTP-клиент."""
    settings = Settings(
        telegram_token="1:A", telegram_proxy="", openai_api_key="k",
        openai_base_url="u", openai_proxy="http://127.0.0.1:10801",
        pinecone_api_key="p", pinecone_index="i",
    )

    assert settings.openai_http_client_kwargs == {
        "proxy": "http://127.0.0.1:10801",
        "trust_env": False,
    }
