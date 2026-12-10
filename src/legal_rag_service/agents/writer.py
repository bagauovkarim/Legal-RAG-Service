from ..workflow.state import RAGState
from ..core.llm import invoke_llm

def make_writer_node(llm, prompt):

    def writer_node(state: RAGState):
        question = state["question"]
        documents = state["documents"]
        source_text_list = []

        for number, document in enumerate(documents, start=1):
            article_heading = document.get("article_heading")
            article_line = ""
            if article_heading:
                article_line = f"Раздел документа: {article_heading}\n"
            source_text = (
                        f"Источник {number}. {document['title']}\n"
                        f"{article_line}"
                        f"Ссылка: {document['url']}\n"
                        f"Текст: {document['text']}"
            )
            source_text_list.append(source_text)

        block_documents = "\n\n".join(source_text_list)
        user_message = f"Вопрос пользователя: {question} \n Найденные документы: \n {block_documents}"
        response = invoke_llm(llm, [("system", prompt), ("human", user_message)])

        return {
            "answer": response.content,
            "messages": [response]
        }

    return writer_node