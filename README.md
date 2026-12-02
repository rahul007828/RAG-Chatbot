# PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions about their own PDF documents.

The system extracts text from a PDF, splits it into chunks, converts the chunks into embeddings, stores them in ChromaDB, retrieves relevant information for a user query, and uses an LLM to generate a grounded answer with source/page information.

## Architecture

PDF
↓
Text Extraction
↓
Chunking
↓
Embeddings
↓
ChromaDB
↓
User Question
↓
Query Rewriting
↓
Query Embedding
↓
Semantic Retrieval
↓
Relevance Check
↓
Relevant Context
↓
LLM
↓
Grounded Answer
↓
Source Citation

## Features

- PDF text extraction
- Page-aware document ingestion
- Text chunking with overlap
- Sentence-aware chunking experiments
- Sentence Transformer embeddings
- ChromaDB vector database
- Semantic search
- Retrieval evaluation
- Distance analysis
- Retrieval relevance threshold
- Query rewriting for conversational questions
- Grounded LLM responses
- Conversation history
- Streaming responses
- Source and page citations
- Rejection of unsupported questions

## Technologies

- Python
- PyPDF
- Sentence Transformers
- ChromaDB
- Groq API
- Hugging Face
- python-dotenv

## Embedding Model

The project uses:

`all-MiniLM-L6-v2`

The model generates 384-dimensional embeddings.

## LLM

The chatbot uses the Groq API with:

`openai/gpt-oss-20b`

## Retrieval

The system retrieves the top relevant chunks from ChromaDB.

A retrieval-distance evaluation was performed using both relevant and irrelevant questions.

The evaluation produced clear separation between relevant and irrelevant queries for the sample document.

The relevance threshold used by the application is an empirically chosen starting point based on the evaluation data.

## Grounding

The LLM is instructed to answer using only the retrieved document context.

If sufficient relevant information cannot be retrieved, the system responds that the answer could not be found in the document.

This reduces unsupported answers but does not mathematically guarantee zero hallucinations.

## Source Citations

Retrieved chunks contain metadata including:

- Source filename
- PDF page number
- Retrieval distance

The chatbot displays these sources after generating an answer.

## Conversation Support

The chatbot maintains a limited conversation history.

Follow-up questions such as:

"What are its main principles?"

can be rewritten into a standalone search query using the previous conversation context.

## Project Structure

```text
04.RAG/
│
├── data/
│   └── sample.pdf
│
├── chroma_db/
│
├── .venv/
│
├── .env
│
├── .gitignore
│
├── requirements.txt
│
├── extract_pdf.py
├── chunk_text.py
├── embed_chunks.py
├── ingest.py
├── retrieve.py
├── evaluate_rag.py
├── smart_chunk.py
├── evaluate_answers.py
└── rag.py