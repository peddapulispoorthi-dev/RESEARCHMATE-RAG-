from pypdf import PdfReader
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
