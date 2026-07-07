from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from prompts import RAG_PROMPT

def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )

def build_rag_chain(retriever):
    model= init_chat_model(
        "gpt-4o"
    )
    parser= StrOutputParser()

    chain=(
        {
            "context":
            retriever | format_docs, #retriever(question)

            "question":
            RunnablePassthrough() #(question)
        }
        | RAG_PROMPT
        | model
        | parser
    )

    return chain