from dotenv import load_dotenv

from ingestion import load_webpage, split_documents
from vectorstore import build_vector_store
from retriever import build_retriever_pipeline
from rag_chain import build_rag_chain

load_dotenv()

# ======================================================
# STEP 1 : Load Documents
# ======================================================

URL = "https://lilianweng.github.io/posts/2023-06-23-agent/"

print("Loading documents...")
documents = load_webpage(URL)
print(f"Loaded {len(documents)} document(s).")

# ======================================================
# STEP 2 : Split Documents
# ======================================================

print("\nSplitting documents...")
chunks = split_documents(documents)
print(f"Created {len(chunks)} chunks.")

# ======================================================
# STEP 3 : Build Vector Store
# ======================================================

print("\nBuilding Vector Store...")
vector_store = build_vector_store(chunks)
print("✅ Vector Store Created")

# ======================================================
# STEP 4 : Build Retriever Pipeline
# ======================================================

print("\nBuilding Retriever Pipeline...")
retriever = build_retriever_pipeline(vector_store)
print("✅ Retriever Pipeline Ready")

# ======================================================
# STEP 5 : Build RAG Chain
# ======================================================

print("\nBuilding RAG Chain...")
rag_chain = build_rag_chain(retriever)
print("✅ RAG Chain Ready")

# ======================================================
# STEP 6 : Chatbot
# ======================================================

print("\n" + "=" * 60)
print("🤖 Production RAG Chatbot")
print("Type 'exit' to quit.")
print("=" * 60)

while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("\n👋 Goodbye!")
        break

    if not question:
        continue

    try:
        response = rag_chain.invoke(question)

        print("\nAssistant:")
        print(response)

    except Exception as e:
        print("\n❌ Error:")
        print(e)