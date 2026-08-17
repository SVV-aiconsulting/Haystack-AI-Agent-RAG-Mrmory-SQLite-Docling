"""Тесты реестра документов базы знаний."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.database.connection import Database
from app.database.repository import DocumentRepository
from app.models import DocumentRecord

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def documents(tmp_path: Path):
    """Открывает временную базу данных и отдаёт репозиторий документов.

    :param tmp_path: Временная папка, выдаваемая pytest.
    :yield: Репозиторий реестра документов.
    """
    database = Database(tmp_path / "test.db")
    await database.connect()
    yield DocumentRepository(database)
    await database.close()


async def test_добавляет_и_находит_источник(documents: DocumentRepository) -> None:
    """Запись сохраняется и находится по идентификатору и по имени."""
    await documents.upsert(
        DocumentRecord("abc123", "faq.pdf", "file", chunks=7, size_bytes=1024, summary="Кратко")
    )

    by_id = await documents.get_by_doc_id("abc123")
    by_source = await documents.get_by_source("faq.pdf")

    assert by_id is not None and by_id.source == "faq.pdf"
    assert by_id.summary == "Кратко"
    assert by_source is not None and by_source.doc_id == "abc123"


async def test_повторная_загрузка_обновляет_запись(documents: DocumentRepository) -> None:
    """Переиндексация документа не плодит дубликаты, а обновляет данные."""
    await documents.upsert(DocumentRecord("abc123", "faq.pdf", "file", 7, 1024, "Старое"))
    await documents.upsert(DocumentRecord("abc123", "faq.pdf", "file", 9, 2048, "Новое"))

    records = await documents.list_all()

    assert len(records) == 1
    assert records[0].chunks == 9
    assert records[0].summary == "Новое"


async def test_список_отсортирован_по_имени(documents: DocumentRepository) -> None:
    """Источники выводятся по алфавиту независимо от порядка загрузки."""
    await documents.upsert(DocumentRecord("id2", "Яблоко.pdf", "file", 1, 1))
    await documents.upsert(DocumentRecord("id1", "антилопа.pdf", "file", 1, 1))

    assert [record.source for record in await documents.list_all()] == [
        "антилопа.pdf",
        "Яблоко.pdf",
    ]


async def test_удаляет_источник(documents: DocumentRepository) -> None:
    """После удаления запись из реестра исчезает."""
    await documents.upsert(DocumentRecord("abc123", "faq.pdf", "file", 7, 1024))

    await documents.delete("abc123")

    assert await documents.list_all() == []
    assert await documents.get_by_doc_id("abc123") is None


async def test_переносит_устаревший_json_реестр(
    documents: DocumentRepository, tmp_path: Path
) -> None:
    """Реестр прежней версии переносится в базу и больше не обрабатывается."""
    registry = tmp_path / "knowledge_registry.json"
    registry.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "source": "old.pdf",
                        "doc_id": "old00000000001",
                        "chunks": 5,
                        "size_bytes": 500,
                        "uploaded_at": "2026-01-01T00:00:00",
                        "kind": "file",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    imported = await documents.import_legacy_registry(registry)

    assert imported == 1
    assert (await documents.get_by_source("old.pdf")).chunks == 5
    # Файл переименован, поэтому повторный запуск ничего не переносит.
    assert not registry.exists()
    assert await documents.import_legacy_registry(registry) == 0


async def test_перенос_не_затирает_свежие_данные(
    documents: DocumentRepository, tmp_path: Path
) -> None:
    """Документ, уже переиндексированный новой версией, остаётся с новым резюме."""
    await documents.upsert(DocumentRecord("old00000000001", "old.pdf", "file", 9, 900, "Новое"))
    registry = tmp_path / "knowledge_registry.json"
    registry.write_text(
        json.dumps(
            {"documents": [{"source": "old.pdf", "doc_id": "old00000000001",
                            "chunks": 5, "size_bytes": 500, "kind": "file"}]}
        ),
        encoding="utf-8",
    )

    await documents.import_legacy_registry(registry)

    record = await documents.get_by_source("old.pdf")
    assert record.chunks == 9
    assert record.summary == "Новое"
