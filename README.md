# ContextLens

**Ask questions about a PDF. Get answers grounded in its contents, with source-page references.**

ContextLens is a terminal-based Retrieval-Augmented Generation (RAG) app for
exploring one PDF at a time. It retrieves relevant passages from the document
and uses Gemini to answer questions based on that context.

A practical use case is interview preparation with a resume: ask about your
experience, projects, and skills, or explore questions an interviewer might
ask about them.

## Example prompts

- “What interview questions might an interviewer ask about my projects?”
- “Which experience on my resume best demonstrates my problem-solving skills?”
- “Summarize my experience with Python using my resume.”

## How it works

```text
PDF -> load pages -> split into overlapping chunks -> Gemini embeddings -> FAISS
                                                              |
Question -> embed query -> retrieve the most relevant chunks -> Gemini answer
                                                              |
                                             answer + source page numbers
```

1. **Load:** `PyPDFLoader` reads the PDF page by page.
2. **Split:** `RecursiveCharacterTextSplitter` creates overlapping chunks
   (500 characters, with 50 characters of overlap).
3. **Index:** Gemini embeddings represent each chunk; FAISS stores them for
   similarity search.
4. **Answer:** The app retrieves the three most relevant chunks and passes them
   with the question to Gemini 3.5 Flash-Lite. It prints the answer and source
   page numbers.

## Tech stack

- Python
- LangChain
- Google Gemini (`gemini-embedding-001` and `gemini-3.5-flash-lite`)
- FAISS
- PyPDF

## Setup

### Windows (PowerShell)

```powershell
git clone https://github.com/<your-username>/contextlens-pdf-rag.git
cd contextlens-pdf-rag
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey),
then replace the placeholder in `.env`:

```text
GOOGLE_API_KEY=your-gemini-api-key
```

Put a PDF you want to explore at `data/sample.pdf`, or update `PDF_PATH` in
`main.py` to point to your file. Then run:

```powershell
python main.py
```

You can also run the app without activating the virtual environment:

```powershell
.\.venv\Scripts\python.exe main.py
```

### macOS and Linux

```bash
git clone https://github.com/<your-username>/contextlens-pdf-rag.git
cd contextlens-pdf-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your API key to `.env`, put your PDF at `data/sample.pdf` (or update
`PDF_PATH`), and run `python main.py`.

## Current scope

- Processes one PDF per run.
- Builds the FAISS index in memory when the app starts.
- Uses a terminal prompt; it does not provide a web UI or conversation memory.
- Answers can be incomplete or incorrect, so verify important details against
  the source document.

## Privacy

The PDF is loaded locally, but its text is sent to Google Gemini to create
embeddings and generate answers. Only use documents you are comfortable
processing through that service. Do not commit your API key or a personal
resume to a public repository.
