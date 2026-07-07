from langchain_core.vectorstores import InMemoryVectorStore

from embeddings import get_embeddings

def build_vector_store(chunks):
    embeddings= get_embeddings() #returns embedding object

    vector_store = InMemoryVectorStore(
        embedding=embeddings
    )# creates an empty database

    vector_store.add_documents(
        documents=chunks
    )
    # stores vector+orig chunk+metadata+Id
    return vector_store