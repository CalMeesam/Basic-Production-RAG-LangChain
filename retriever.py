from langchain_core.vectorstores import VectorStoreRetriever
from langchain.chat_models import init_chat_model

from langchain_classic.retrievers import MultiQueryRetriever

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.chain_extract import LLMChainExtractor
def build_basic_retriever(
    vector_store
) -> VectorStoreRetriever:
    """
    Create a basic similarity search retriever.
    """

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4
        }
    )


def build_multi_query_retriever(
        retriever,
):
    """
    Wrap a retriever with a Multi-Query Retriever
    """
    llm = init_chat_model(
        "gpt-4o"
    )

    return MultiQueryRetriever.from_llm(
        retriever=retriever,
        llm=llm,
    )

def build_contextual_compression_retriever(
        retriever,
):
    """wrap a retriever with contextual compression"""

    llm= init_chat_model(
        "gpt-4o"
    )

    compressor = LLMChainExtractor.from_llm(
        llm
    )

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever,
    )
# --------------------------------------------------
# Step 3 : Final Retriever Pipeline
# --------------------------------------------------

def build_retriever_pipeline(
    vector_store,
):
    """
    Build the complete retrieval pipeline.
    """

    retriever = build_basic_retriever(
        vector_store
    )

   
    
    retriever = build_multi_query_retriever(
        retriever
    )
    
    retriever = build_contextual_compression_retriever(
    retriever
    )

    return retriever