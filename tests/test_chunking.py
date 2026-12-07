import pytest

from legal_rag_service.documents.chunking import make_document_chunks, protect_lists


INTRO = "Требование действует в одном из следующих случаев:"


def test_chunking_keeps_complete_legal_list_and_its_article_heading(tokenizer):
    heading = "Статья 18. Правила возврата"
    list_blocks = [INTRO, "Существенный недостаток;", "Просрочка ремонта;", "Повторные ремонты."]
    next_heading = "Статья 19. Другие правила"
    blocks = [
        heading,
        "Покупатель может предъявить требование продавцу по месту покупки товара.",
        *list_blocks,
        next_heading,
        "1. Следующий раздел.",
    ]
    document = {
        "id": "law",
        "kind": "legal_act",
        "title": "Закон",
        "url": "https://example.test/law",
        "blocks": blocks,
    }

    chunks = make_document_chunks(document, tokenizer, max_tokens=16)

    matching = [chunk for chunk in chunks if "\n".join(list_blocks) in chunk["text"]]
    assert len(matching) == 1
    assert matching[0]["article_heading"] == heading
    assert chunks[-1]["article_heading"] == next_heading
    assert " ".join(chunk["text"] for chunk in chunks).split() == " ".join(blocks).split()
    assert all(len(tokenizer.encode(chunk["text"])) <= 16 for chunk in chunks)


@pytest.mark.parametrize(
    ("blocks", "limit"),
    [
        ([INTRO, "Первое условие;", "Второе условие."], 5),
        ([INTRO, "Первое условие;"], 100),
        ([INTRO, "Первое условие;", "Статья 20. Другой раздел."], 100),
        ([INTRO, "Первое условие;", "4.2. Новый пункт."], 100),
    ],
)
def test_protect_lists_preserves_blocks_it_cannot_merge(blocks, limit, tokenizer):
    assert protect_lists(blocks, tokenizer, max_tokens=limit) == blocks
