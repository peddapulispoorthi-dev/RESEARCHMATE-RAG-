import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
model=SentenceTransformer("all-MiniLM-L6-v2")
def embed_texts(texts):
    vectors=model.encode(
        texts,
        normalize_embeddings=True
    )
    return vectors
def build_index(chunks):
    vectors=embed_texts([c["text"]for c in chunks])
    index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index
def search(question, index, chunks, k=10):
    q = embed_texts([question])
    scores, ids = index.search(q, k)
    results = []
    for i, score in zip(ids[0], scores[0]):
        results.append((chunks[i], float(score)))
    return results
def load_pdf(path):
    reader=PdfReader(path)
    pages=[]
    for i,page in enumerate(reader.pages):
        text=page.extract_text()or ""
        pages.append({
            "page":i+1,
            "text":text
        })
    return pages
def chunk_pages(pages,chunk_size=800,overlap=150):
    chunks=[]
    for p in pages:
        text=p["text"]
        start=0
        while start<len(text):
            end=start+chunk_size
            chunks.append({
                "page":p["page"],
                "text":text[start:end]
            })
            if end>=len(text):
                break
            start=end-overlap
    return chunks
if __name__=="__main__":
    pages=load_pdf("sample.pdf")
    print(len(pages))
    print(pages[0]["text"][:500])
    chunks=chunk_pages(pages,500)
    print(len(chunks))
    print(chunks[0]["text"])
    vectors=embed_texts([c["text"]for c in chunks])
    print("Embedding shape:",vectors.shape)
    index=build_index(chunks)
    print("FAISS Index built successfully.")
    print("Total vectors stored:",index.ntotal)
    results = search(
    "What is an operating system?",
    index,
    chunks,
    k=4
    )
    for chunk, score in results:
        print("\nSimilarity:", round(score, 3))
        print("Page:", chunk["page"])
        print("Text:", chunk["text"][:300])
