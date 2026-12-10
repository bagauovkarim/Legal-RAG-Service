from unittest.mock import Mock

import pytest

from legal_rag_service.agents.moderation import make_moderation_node
from legal_rag_service.core.schemas import ModerationDecision
from legal_rag_service.workflow.state import make_initial_state


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Можно ли вернуть товар без чека?", True),
        ("Какая завтра погода?", False),
    ],
)
def test_moderation_forwards_structured_decision(question, expected):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = ModerationDecision(
        is_relevant=expected,
        reason="Тестовое решение модели",
    )
    prompt = "Проверь, относится ли вопрос к правам потребителя."
    moderate = make_moderation_node(llm, prompt)

    assert moderate(make_initial_state(question)) == {
        "is_relevant": expected,
        "moderation_reason": "Тестовое решение модели",
    }
    llm.with_structured_output.assert_called_once_with(ModerationDecision)
    llm.with_structured_output.return_value.invoke.assert_called_once_with(
        [("system", prompt), ("human", question)]
    )
