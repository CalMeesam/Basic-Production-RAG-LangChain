# Create Document Object and Split Them

import bs4
import requests

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_webpage(url: str):
    response = requests.get(url, timeout=20)
    response.raise_for_status() # raises HTTP error

    bs4_strainer = bs4.SoupStrainer(
        class_=("post-title","post-header","post-content")
    )
    soup = bs4.BeautifulSoup(
        response.text,
        "html.parser",
        parse_only=bs4_strainer

    )

    return [
        Document(
            page_content=soup.get_text(),
            metadata={
                "source":url
            }
        )
    ]

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index= True
    )

    return splitter.split_documents(documents)
