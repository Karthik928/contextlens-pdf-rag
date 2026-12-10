"""
RAG Q&A Bot over a PDF
----------------------
Pipeline: Load PDF -> Split into chunks -> Embed chunks -> Store in FAISS
          -> On each question: embed query -> retrieve top-k similar chunks
          -> pass them + question to the LLM -> get a grounded answer.

Before running:
  1. pip install -r requirements.txt
  2. Get a free Gemini API key: https://aistudio.google.com/apikey
  3. Copy .env.example to .env and replace the placeholder with your key, OR
     set GOOGLE_API_KEY in your shell (PowerShell: $env:GOOGLE_API_KEY="your-key-here")
  4. Drop any PDF into the data/ folder and update PDF_PATH below.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA

load_dotenv()  # reads GOOGLE_API_KEY from a .env file if present

PDF_PATH = "data/sample.pdf"  # <-- put your own PDF here
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3


def build_qa_chain(pdf_path: str) -> RetrievalQA:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and replace "
            "the placeholder, or set the key in your shell environment."
        )

    # 1. Load the document
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} page(s) from {pdf_path}")

    # 2. Split into overlapping chunks so context isn't cut mid-sentence
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Embed each chunk and store the vectors in a local FAISS index
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=api_key
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Wire up a retriever (fetches the most relevant chunks for a query)
    #    and an LLM to turn (question + retrieved chunks) into an answer
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0
    )

    return RetrievalQA.from_chain_type(
        llm=llm, retriever=retriever, return_source_documents=True
    )


def main():
    qa_chain = build_qa_chain(PDF_PATH)
    print("\nRAG bot ready. Ask a question about the document (or type 'quit').\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue

        result = qa_chain.invoke({"query": query})
        pages = sorted({doc.metadata.get("page", "?") for doc in result["source_documents"]})

        print(f"\nBot: {result['result']}")
        print(f"(sourced from page(s): {pages})\n")


if __name__ == "__main__":
    main()
