"""Тесты списка поддерживаемых форматов и идентификаторов источников."""

from __future__ import annotations

import pytest

from app.ingestion.formats import ALLOWED_FORMATS, SUPPORTED_EXTENSIONS, format_list, is_supported
from app.ingestion.identity import document_id


@pytest.mark.parametrize(
    "filename",
    ["dogovor.pdf", "отчёт.DOCX", "table.xlsx", "слайды.pptx", "readme.md",
     "page.html", "data.csv", "notes.txt", "scan.png", "photo.JPG"],
)
def test_поддерживаемые_форматы_принимаются(filename: str) -> None:
    """Расширение распознаётся независимо от регистра."""
    assert is_supported(filename) is True


@pytest.mark.parametrize("filename", ["archive.zip", "video.mp4", "script.py", "без_расширения"])
def test_неподдерживаемые_форматы_отклоняются(filename: str) -> None:
    """Файлы, которые база знаний не обрабатывает, отсеиваются до загрузки."""
    assert is_supported(filename) is False


def test_список_форматов_непустой_и_согласован() -> None:
    """Перечень для сообщений пользователю строится из того же источника правды."""
    assert SUPPORTED_EXTENSIONS
    assert ALLOWED_FORMATS
    for extension in SUPPORTED_EXTENSIONS:
        assert extension in format_list()


def test_идентификатор_источника_устойчив() -> None:
    """Одно и то же имя всегда даёт один идентификатор — это делает загрузку повторяемой."""
    assert document_id("faq.pdf") == document_id("faq.pdf")
    assert document_id("faq.pdf") != document_id("faq2.pdf")


def test_идентификатор_помещается_в_кнопку_telegram() -> None:
    """Идентификатор короткий: callback_data кнопки ограничен 64 байтами."""
    long_url = "https://example.com/" + "очень-длинный-адрес/" * 20

    doc_id = document_id(long_url)

    assert len(doc_id) == 16
    assert doc_id.isalnum()
