"""Компонент Haystack: превращение найденных фрагментов в текст для модели.

Ретривер возвращает объекты документов вместе с векторами эмбеддингов. Отдавать
их модели как есть нельзя: векторы бесполезны для ответа и занимают почти весь
контекст. Компонент отбирает достаточно близкие фрагменты и оформляет их в
короткий текст с указанием источника и страницы, чтобы агент мог сослаться на
конкретное место документа.
"""

from __future__ import annotations

import logging

from haystack import Document, component

logger = logging.getLogger(__name__)

# Текст, который получает агент, если ничего подходящего в базе знаний нет.
NOTHING_FOUND = "В базе знаний нет сведений по этому запросу."


@component
class ContextBuilder:
    """Отбирает релевантные фрагменты и собирает из них текст контекста."""

    def __init__(self, score_threshold: float) -> None:
        """
        :param score_threshold: Порог близости от 0 до 1. Фрагменты с оценкой ниже
            считаются нерелевантными и модели не передаются.
        """
        self._score_threshold = score_threshold

    @component.output_types(context=str)
    def run(self, documents: list[Document]) -> dict[str, str]:
        """Оформляет найденные фрагменты в текст со ссылками на источники.

        :param documents: Фрагменты, найденные ретривером, с оценкой близости.
        :return: Словарь с ключом ``context`` — готовый текст для агента.
        """
        relevant = [
            document
            for document in documents
            if document.score is not None and document.score >= self._score_threshold
        ]
        best_score = max((document.score or 0.0 for document in documents), default=0.0)
        logger.info(
            "Поиск в базе знаний: найдено %s, релевантных %s (порог %.2f, лучшая близость %.3f)",
            len(documents), len(relevant), self._score_threshold, best_score,
        )

        if not relevant:
            return {"context": NOTHING_FOUND}

        blocks = [_format_fragment(document) for document in relevant]
        return {"context": "\n\n".join(blocks)}


def _format_fragment(document: Document) -> str:
    """Оформляет один фрагмент как блок текста с указанием источника.

    :param document: Найденный фрагмент с метаданными.
    :return: Текст вида ``[Источник: файл.pdf, стр. 3 — Раздел]\\n<текст фрагмента>``.
    """
    parts = [f"Источник: {document.meta.get('source', 'неизвестен')}"]
    page = document.meta.get("page")
    if page:
        parts.append(f"стр. {page}")
    headings = document.meta.get("headings")
    if headings:
        parts.append(str(headings))
    return f"[{', '.join(parts)}]\n{document.content}"
