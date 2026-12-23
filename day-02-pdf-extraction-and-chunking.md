# Day 2 – PDF Text Extraction and Chunking

## What I Built

Today, I implemented the document-processing stage of my RAG PDF Question Answering project using Python and PyPDF.

### 1. PDF Text Extraction

- Used the `PdfReader` class from the `pypdf` library to read PDF documents.
- Extracted text from each page using `extract_text()`.
- Stored the extracted text along with its original page number.
- Implemented a function called `load_pdf()`.

### 2. Text Chunking

- Implemented `chunk_pages()` to divide large PDF text into smaller pieces called chunks.
- Used a chunk size of 800 characters.
- Used an overlap of 150 characters between consecutive chunks.
- Preserved page numbers for each chunk.

### 3. Chunk Size Experiment

I experimented with different chunk sizes to understand their effect.

| Chunk size | Number of chunks |
|---|---:|
| 800 characters | 72 |
| 500 characters | 127 |

**Observation:** Smaller chunk sizes generally produce more chunks. However, more chunks do not automatically mean better retrieval accuracy.

### 4. Why Chunking Is Important

Chunking divides large documents into smaller, manageable sections. This allows the RAG system to retrieve only the relevant information instead of processing the entire PDF for every question.

Overlap helps preserve context when an important sentence or explanation is split between two chunks.

### 5. Functions Implemented

- `load_pdf()` – Reads the PDF and extracts page-wise text.
- `chunk_pages()` – Splits extracted text into smaller chunks.

### 6. What I Learned

- How to extract text from PDF documents using Python.
- How Python dictionaries store page numbers and extracted text.
- How string slicing works for creating chunks.
- Why chunk size and overlap matter in RAG applications.
- How document preprocessing prepares data for semantic search.

### Next Step

Convert the text chunks into numerical embeddings using a Sentence Transformer model and store them in FAISS for similarity-based retrieval.
