"""Тесты компонента подготовки метаданных фрагментов."""

from __future__ import annotations

from haystack import Document

from app.pipelines.components.meta_enricher import MetaEnricher


def _chunk(text: str, headings: list[str] | None = None, page: int | None = None) -> Document:
    """Создаёт фрагмент в том виде, в каком его отдаёт конвертер Docling.

    :param text: Текст фрагмента.
    :param headings: Цепочка заголовков раздела.
    :param page: Номер страницы, если формат её сообщает.
    :return: Фрагмент с метаданными ``dl_meta``.
    """
    provenance = [{"page_no": page}] if page is not None else []
    return Document(
        content=text,
        meta={
            "dl_meta": {
                "text": text,
                "meta": {
                    "headings": headings or [],
                    "doc_items": [{"self_ref": "#/texts/1", "prov": provenance}],
                },
            }
        },
    )


def test_переносит_заголовки_и_страницу() -> None:
    """Заголовки разделов и номер страницы попадают в плоские метаданные."""
    chunks = [_chunk("Текст", headings=["Договор", "Раздел 1"], page=3)]

    result = MetaEnricher().run(chunks, doc_id="abc123", source="dogovor.pdf", kind="file")
    meta = result["documents"][0].meta

    assert meta["headings"] == "Договор > Раздел 1"
    assert meta["page"] == 3
    assert meta["doc_id"] == "abc123"
    assert meta["source"] == "dogovor.pdf"
    assert meta["kind"] == "file"


def test_страница_отсутствует_у_форматов_без_страниц() -> None:
    """Для Markdown и веб-страниц поле страницы не добавляется."""
    chunks = [_chunk("Текст без страниц", headings=["Заголовок"])]

    meta = MetaEnricher().run(chunks, doc_id="abc123", source="page.md", kind="file")
    assert "page" not in meta["documents"][0].meta


def test_идентификаторы_фрагментов_последовательны() -> None:
    """Фрагменты получают предсказуемые идентификаторы вида doc_id-номер."""
    chunks = [_chunk("Первый"), _chunk("Второй"), _chunk("Третий")]

    documents = MetaEnricher().run(chunks, doc_id="abc123", source="f.txt", kind="file")["documents"]

    assert [document.id for document in documents] == ["abc123-0", "abc123-1", "abc123-2"]
    assert [document.meta["chunk_index"] for document in documents] == [0, 1, 2]


def test_вложенная_структура_docling_не_попадает_в_метаданные() -> None:
    """``dl_meta`` отбрасывается: Pinecone хранит только простые значения."""
    documents = MetaEnricher().run(
        [_chunk("Текст", headings=["А"])], doc_id="abc123", source="f.txt", kind="file"
    )["documents"]

    assert "dl_meta" not in documents[0].meta


def test_фрагмент_без_метаданных_docling_не_ломает_обработку() -> None:
    """Фрагмент без ``dl_meta`` обрабатывается с пустыми заголовками."""
    documents = MetaEnricher().run(
        [Document(content="Просто текст")], doc_id="abc123", source="f.txt", kind="url"
    )["documents"]

    assert documents[0].meta["headings"] == ""
    assert documents[0].content == "Просто текст"
