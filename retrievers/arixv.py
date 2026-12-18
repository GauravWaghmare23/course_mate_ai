from langchain_arxiv import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

docs = retriever.invoke("Large language models")

print("Total papers:", len(docs))

for i, doc in enumerate(docs, start=1):
    metadata = doc.metadata

    print(f"\nPaper {i}")
    print("Title:", metadata.get("title"))
    print("Authors:", metadata.get("authors"))
    print("Published:", metadata.get("published"))
    print("Entry ID:", metadata.get("entry_id"))
    print("\nContent:")
    print(doc.page_content[:500])