"""Тесты сборки текста контекста из найденных фрагментов."""

from __future__ import annotations

from haystack import Document

from app.pipelines.components.context_builder import NOTHING_FOUND, ContextBuilder


def _found(text: str, score: float, **meta) -> Document:
    """Создаёт фрагмент в том виде, в каком его возвращает ретривер.

    :param text: Текст фрагмента.
    :param score: Оценка близости к запросу.
    :param meta: Дополнительные метаданные (source, page, headings).
    :return: Найденный фрагмент.
    """
    return Document(content=text, meta=meta, score=score)


def test_отбрасывает_фрагменты_ниже_порога() -> None:
    """В контекст попадают только достаточно близкие фрагменты."""
    documents = [
        _found("Подходит", 0.80, source="a.pdf"),
        _found("Не подходит", 0.10, source="b.pdf"),
    ]

    context = ContextBuilder(score_threshold=0.35).run(documents)["context"]

    assert "Подходит" in context
    assert "Не подходит" not in context


def test_сообщает_когда_ничего_не_найдено() -> None:
    """Если релевантных фрагментов нет, агент получает явное сообщение об этом."""
    documents = [_found("Далёкий фрагмент", 0.05, source="a.pdf")]

    assert ContextBuilder(score_threshold=0.35).run(documents)["context"] == NOTHING_FOUND
    assert ContextBuilder(score_threshold=0.35).run([])["context"] == NOTHING_FOUND


def test_указывает_источник_страницу_и_раздел() -> None:
    """Каждый фрагмент подписан источником, чтобы агент мог на него сослаться."""
    documents = [_found("Пеня 0,1%", 0.9, source="dogovor.pdf", page=4, headings="Договор > Раздел 3")]

    context = ContextBuilder(score_threshold=0.35).run(documents)["context"]

    assert "Источник: dogovor.pdf" in context
    assert "стр. 4" in context
    assert "Договор > Раздел 3" in context
    assert "Пеня 0,1%" in context


def test_фрагмент_без_оценки_не_учитывается() -> None:
    """Фрагмент без оценки близости считается нерелевантным."""
    documents = [Document(content="Без оценки", meta={"source": "a.pdf"})]

    assert ContextBuilder(score_threshold=0.35).run(documents)["context"] == NOTHING_FOUND
