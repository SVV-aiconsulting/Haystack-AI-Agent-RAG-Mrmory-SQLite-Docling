"""Форматы документов, которые принимает база знаний.

Единственный источник правды о поддерживаемых расширениях: на него опираются
и проверка входящего файла в боте, и настройка конвертера Docling. Благодаря
этому список форматов нельзя случайно рассинхронизировать между слоями.
"""

from __future__ import annotations

from pathlib import Path

from docling.datamodel.base_models import InputFormat

# Расширение файла -> формат Docling. Порядок влияет на порядок в подсказках бота.
EXTENSION_TO_FORMAT: dict[str, InputFormat] = {
    ".pdf": InputFormat.PDF,
    ".docx": InputFormat.DOCX,
    ".xlsx": InputFormat.XLSX,
    ".pptx": InputFormat.PPTX,
    ".md": InputFormat.MD,
    ".html": InputFormat.HTML,
    ".htm": InputFormat.HTML,
    ".csv": InputFormat.CSV,
    # Простой текст Docling разбирает тем же обработчиком, что и Markdown.
    ".txt": InputFormat.MD,
    ".png": InputFormat.IMAGE,
    ".jpg": InputFormat.IMAGE,
    ".jpeg": InputFormat.IMAGE,
    ".tif": InputFormat.IMAGE,
    ".tiff": InputFormat.IMAGE,
    ".bmp": InputFormat.IMAGE,
    ".webp": InputFormat.IMAGE,
}

# Расширения для проверок и сообщений пользователю.
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(EXTENSION_TO_FORMAT)

# Форматы Docling, разрешённые конвертеру (без повторов).
ALLOWED_FORMATS: list[InputFormat] = list(dict.fromkeys(EXTENSION_TO_FORMAT.values()))

# Расширения, для которых нужен OCR: без него текст с картинки не извлечь.
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    extension
    for extension, input_format in EXTENSION_TO_FORMAT.items()
    if input_format is InputFormat.IMAGE
)


def is_supported(filename: str) -> bool:
    """Проверяет, поддерживается ли формат файла.

    :param filename: Имя файла или путь к нему.
    :return: ``True``, если расширение есть в списке поддерживаемых.
    """
    return Path(filename).suffix.lower() in EXTENSION_TO_FORMAT


def format_list() -> str:
    """Возвращает перечень расширений одной строкой для сообщений пользователю.

    :return: Строка вида ``.pdf, .docx, .xlsx …``.
    """
    return ", ".join(SUPPORTED_EXTENSIONS)
