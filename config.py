from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

#LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
#LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")
#LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")