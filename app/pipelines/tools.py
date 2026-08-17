"""Инструменты агента.

Агент не получает содержимое базы знаний вместе с вопросом — вместо этого он
сам решает, нужно ли обратиться к документам, и вызывает подходящий инструмент.
Благодаря этому обычная реплика вроде «спасибо» не тратит запрос к базе, а
вопрос по документу гарантированно опирается на найденные фрагменты.

Инструменты работают асинхронно: они обращаются к базе данных и к сети, и
блокировать ими цикл событий бота нельзя.
"""

from __future__ import annotations

import logging

from haystack import Pipeline
from haystack.tools import PipelineTool, Tool

from app.database.repository import DocumentRepository

logger = logging.getLogger(__name__)

SEARCH_TOOL_NAME = "search_knowledge_base"


def build_search_tool(retrieval_pipeline: Pipeline) -> PipelineTool:
    """Оборачивает пайплайн поиска в инструмент агента.

    :param retrieval_pipeline: Пайплайн поиска по базе знаний.
    :return: Инструмент, принимающий вопрос и возвращающий текст найденных фрагментов.
    """
    return PipelineTool(
        pipeline=retrieval_pipeline,
        input_mapping={"query": ["text_embedder.text"]},
        output_mapping={"context_builder.context": "context"},
        name=SEARCH_TOOL_NAME,
        description=(
            "Ищет сведения в базе знаний по загруженным документам. "
            "Используй при любом вопросе о содержании документов, фактах, цифрах, "
            "условиях и определениях. Передавай запрос словами пользователя, "
            "дополнив его уточнениями из диалога."
        ),
    )


def build_document_tools(documents: DocumentRepository) -> list[Tool]:
    """Создаёт инструменты для работы со списком загруженных источников.

    :param documents: Репозиторий реестра документов.
    :return: Список инструментов агента.
    """

    async def list_documents() -> str:
        """Возвращает перечень источников базы знаний."""
        records = await documents.list_all()
        if not records:
            return "База знаний пуста, документы не загружены."
        lines = [
            f"- {record.source} ({'веб-страница' if record.is_url else 'файл'}), "
            f"фрагментов: {record.chunks}"
            for record in records
        ]
        return "Загруженные источники:\n" + "\n".join(lines)

    async def get_document_summary(source: str) -> str:
        """Возвращает сохранённое резюме документа по его имени."""
        record = await documents.get_by_source(source)
        if record is None:
            known = await documents.list_all()
            names = ", ".join(item.source for item in known) or "список пуст"
            return f"Документ «{source}» не найден. Доступные источники: {names}."
        if not record.summary:
            return f"Для документа «{source}» резюме не сохранено."
        return f"Резюме документа «{source}»:\n{record.summary}"

    return [
        Tool(
            name="list_documents",
            description=(
                "Возвращает список документов и веб-страниц, загруженных в базу знаний. "
                "Используй, когда спрашивают, какие документы есть, что загружено "
                "или о чём ты можешь рассказать."
            ),
            parameters={"type": "object", "properties": {}},
            async_function=list_documents,
        ),
        Tool(
            name="get_document_summary",
            description=(
                "Возвращает краткое резюме конкретного документа по его точному имени. "
                "Сначала узнай имена через list_documents, если пользователь назвал "
                "документ неточно."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Точное имя файла или адрес страницы из списка источников.",
                    }
                },
                "required": ["source"],
            },
            async_function=get_document_summary,
        ),
    ]
