from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from openai import APITimeoutError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from legal_rag_service import api
from legal_rag_service.agents.moderation import make_moderation_node
from legal_rag_service.agents.rag import make_rag_node
from legal_rag_service.agents.writer import make_writer_node
from legal_rag_service.core.schemas import ModerationDecision
from legal_rag_service.workflow.graph import build_graph


@pytest.fixture
def chat(monkeypatch):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = ModerationDecision(
        is_relevant=True, reason="Вопрос по теме"
    )
    llm.invoke.return_value = AIMessage(content="Тестовый ответ")
    fragments = {
        "чек": {"text": "Фрагмент про чек.", "chunk_index": 101, "article_heading": "Статья 18"},
        "срок": {"text": "Фрагмент про срок.", "chunk_index": 116, "article_heading": "Статья 22"},
    }
    search_calls = Mock()

    @tool
    def search(question: str) -> dict:
        """Return a known source fragment for the test search."""
        search_calls(question)
        document = {
            **fragments[question],
            "source_id": "law",
            "title": "Закон",
            "url": "https://example.test/law",
            "score": 0.9,
        }
        return {"documents": [document]}

    graph = build_graph(
        make_moderation_node(llm, "Промпт модерации"),
        make_rag_node(llm, search, "Промпт поиска"),
        make_writer_node(llm, "Промпт ответа"),
        search,
    )
    monkeypatch.setattr(api, "Settings", Mock())
    monkeypatch.setattr(api, "create_service_graph", lambda settings: graph)

    with TestClient(api.app) as client:
        yield client, llm, search, search_calls


def test_chat_rejects_an_off_topic_question_before_searching(chat):
    client, llm, _, search_calls = chat
    llm.with_structured_output.return_value.invoke.return_value = ModerationDecision(
        is_relevant=False, reason="Вопрос вне темы"
    )

    response = client.post("/chat", json={"question": "Какая завтра погода?"})

    assert response.status_code == 200
    assert "Вопрос вне темы" in response.json()["answer"]
    assert response.json()["documents"] == []
    llm.bind_tools.return_value.invoke.assert_not_called()
    search_calls.assert_not_called()
    llm.invoke.assert_not_called()


@pytest.mark.parametrize(
    ("queries", "indices", "headings"),
    [
        ([], [], []),
        (["чек"], [101], ["Статья 18"]),
        (["чек", "срок"], [101, 116], ["Статья 18", "Статья 22"]),
    ],
)
def test_chat_passes_all_requested_search_results_to_writer(chat, queries, indices, headings):
    client, llm, search, search_calls = chat
    llm.bind_tools.return_value.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {"name": search.name, "args": {"question": query}, "id": f"call-{index}"}
            for index, query in enumerate(queries)
        ],
    )
    question = "Расскажите о возврате покупки."

    response = client.post("/chat", json={"question": question})

    assert response.status_code == 200
    assert response.json()["answer"] == "Тестовый ответ"
    assert [doc["chunk_index"] for doc in response.json()["documents"]] == indices
    executed_queries = [call.args[0] for call in search_calls.call_args_list]
    assert sorted(executed_queries) == sorted(queries)
    llm.invoke.assert_called_once()
    writer_input = llm.invoke.call_args.args[0][1][1]
    assert question in writer_input
    assert writer_input.count("Раздел документа:") == len(headings)
    for heading in headings:
        assert f"Раздел документа: {heading}" in writer_input


def test_chat_rejects_a_blank_question_before_calling_llm(chat):
    client, llm, _, _ = chat

    response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 422
    llm.with_structured_output.return_value.invoke.assert_not_called()


def test_chat_reports_invalid_search_arguments(chat):
    client, llm, search, search_calls = chat
    llm.bind_tools.return_value.invoke.return_value = AIMessage(
        content="", tool_calls=[{"name": search.name, "args": {}, "id": "invalid-search"}]
    )

    response = client.post("/chat", json={"question": "Можно ли вернуть товар без чека?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Не удалось выполнить поиск по документам"}
    search_calls.assert_not_called()
    llm.invoke.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ResponseHandlingException(ConnectionError("Qdrant unavailable")),
        UnexpectedResponse(404, "Not Found", b"collection not found", {}),
    ],
    ids=["qdrant-unavailable", "collection-not-found"],
)
def test_chat_reports_search_failure_and_logs_original_exception(chat, caplog, error):
    client, llm, search, search_calls = chat
    llm.bind_tools.return_value.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{"name": search.name, "args": {"question": "чек"}, "id": "failed-search"}],
    )
    search_calls.side_effect = error

    response = client.post("/chat", json={"question": "Можно ли вернуть товар без чека?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Не удалось выполнить поиск по документам"}
    search_calls.assert_called_once_with("чек")
    llm.invoke.assert_not_called()
    assert any(record.exc_info and record.exc_info[1] is error for record in caplog.records)


@pytest.mark.parametrize("stage", ["moderation", "rag", "writer"])
def test_chat_reports_model_timeout_in_any_stage(chat, caplog, stage):
    client, llm, _, _ = chat
    llm.bind_tools.return_value.invoke.return_value = AIMessage(content="")
    invoke = {
        "moderation": llm.with_structured_output.return_value.invoke,
        "rag": llm.bind_tools.return_value.invoke,
        "writer": llm.invoke,
    }[stage]
    timeout = APITimeoutError(httpx.Request("POST", "https://example.test/v1/chat/completions"))
    invoke.side_effect = timeout

    response = client.post("/chat", json={"question": "Можно ли вернуть товар без чека?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Не удалось получить ответ от языковой модели"}
    invoke.assert_called_once()
    assert any(
        record.exc_info and record.exc_info[1].__cause__ is timeout
        for record in caplog.records
    )


def test_chat_reports_moderation_returning_no_decision(chat):
    client, llm, _, search_calls = chat
    llm.with_structured_output.return_value.invoke.return_value = None

    response = client.post("/chat", json={"question": "Можно ли вернуть товар без чека?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Не удалось получить ответ от языковой модели"}
    llm.bind_tools.return_value.invoke.assert_not_called()
    search_calls.assert_not_called()
    llm.invoke.assert_not_called()
