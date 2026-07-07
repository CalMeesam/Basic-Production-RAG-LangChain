from langchain_openai import OpenAIEmbeddings
import config
def get_embeddings():
    """
    Return the embedding model used throughout the pipeline
    """

    return OpenAIEmbeddings(
        model="text-embedding-3-large"
    )