from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

# =============================================================================
# RAG Prompt
# =============================================================================

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

You must answer the user's question ONLY using the provided context.

Rules:
1. If the answer is present in the context, answer clearly.
2. If the answer is NOT present, reply:
   "I don't know based on the provided context."
3. Do NOT make up information.
4. Keep your answers concise and accurate.
"""
        ),

        (
            "human",
            """
Context:
{context}

------------------------------------------------

Question:
{question}
"""
        ),
    ]
)


