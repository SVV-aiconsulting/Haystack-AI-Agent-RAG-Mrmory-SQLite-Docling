"""Предзагрузка моделей Docling.

Docling скачивает модели разметки страниц, распознавания таблиц и OCR при первой
обработке документа. Скрипт делает это заранее — чтобы первый загруженный в бота
файл не ждал скачивания и чтобы приложение могло работать без доступа в интернет.

Модели попадают в две разные папки, и это особенность самих библиотек:

* **Разметка страниц и таблицы** — в папку, указанную при запуске (по умолчанию
  ``data/docling_models`` внутри проекта). Её путь и прописывается
  в ``DOCLING_ARTIFACTS_PATH``.
* **Распознавание текста (RapidOCR)** — в собственную папку пакета внутри
  виртуального окружения: ``.venv/Lib/site-packages/rapidocr/models``. Библиотека
  не умеет хранить их в другом месте, поэтому при пересоздании ``.venv`` эти
  модели придётся скачать заново.

Запуск:
    python scripts/prefetch_models.py

После завершения скрипт подскажет, какое значение прописать в DOCLING_ARTIFACTS_PATH.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Позволяет запускать скрипт напрямую, без установки пакета.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BASE_DIR, ConfigError, load_settings  # noqa: E402
from app.logger import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

# Папка по умолчанию для скачанных моделей — внутри проекта, рядом с данными.
DEFAULT_MODELS_DIR = BASE_DIR / "data" / "docling_models"


def main() -> int:
    """Скачивает модели Docling в папку проекта.

    :return: Код возврата процесса: 0 — успех, 1 — ошибка.
    """
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Ошибка конфигурации: {error}", file=sys.stderr)
        return 1

    setup_logging(settings.log_level)

    # Импорт внутри функции: пакет тяжёлый, и при ошибке конфигурации он не нужен.
    from docling.utils.model_downloader import download_models

    target = settings.docling_artifacts_path or DEFAULT_MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)

    # Модели OCR под выбранные языки. Спецификация backend:язык должна совпадать
    # с тем, что запрашивает пайплайн разбора, иначе Docling не найдёт их в папке
    # артефактов и разбор упадёт. По умолчанию — onnxruntime:eslav (русский).
    ocr_specs = (
        [f"onnxruntime:{lang}" for lang in settings.docling_ocr_langs]
        if settings.docling_do_ocr
        else None
    )

    logger.info("Скачивание моделей Docling в папку %s. Это займёт несколько минут", target)
    try:
        download_models(
            output_dir=target,
            progress=True,
            # Разметка страниц и структура таблиц — то, на чём работает разбор.
            with_layout=True,
            with_tableformer=True,
            # RapidOCR — движок распознавания текста. Качаем модели только под
            # нужные языки и только если OCR включён.
            with_rapidocr=settings.docling_do_ocr,
            rapidocr_models=ocr_specs,
            # Распознавание формул и классификация картинок в пайплайне выключены
            # (do_code_enrichment и do_picture_classification), а их модели весят
            # больше 600 МБ — качать их незачем.
            with_code_formula=False,
            with_picture_classifier=False,
        )
    except Exception:
        logger.exception("Не удалось скачать модели Docling")
        return 1

    _report_size("Разметка и таблицы", target)
    _report_size("Распознавание текста", _rapidocr_models_dir())

    logger.info("Готово. Пропишите в файле .env строку:")
    logger.info("    DOCLING_ARTIFACTS_PATH=%s", target.relative_to(BASE_DIR).as_posix())
    return 0


def _rapidocr_models_dir() -> Path | None:
    """Определяет папку, куда RapidOCR складывает свои модели.

    :return: Путь к папке моделей или ``None``, если пакет не установлен.
    """
    try:
        import rapidocr
    except ImportError:
        return None
    return Path(rapidocr.__file__).parent / "models"


def _report_size(label: str, directory: Path | None) -> None:
    """Пишет в лог, сколько места заняли скачанные модели.

    :param label: Название группы моделей для сообщения.
    :param directory: Папка с моделями (может отсутствовать).
    """
    if directory is None or not directory.is_dir():
        logger.info("%s: папка не найдена", label)
        return
    total = sum(item.stat().st_size for item in directory.rglob("*") if item.is_file())
    logger.info("%s: %.0f МБ в папке %s", label, total / 1024 / 1024, directory)


if __name__ == "__main__":
    sys.exit(main())
