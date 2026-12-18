from langchain_arxiv import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

docs = retriever.invoke("Large language models")

print("Total papers:", len(docs))

for i, doc in enumerate(docs):

    print(f"\nPaper {i+1}")

    print("Title:", doc.metadata.get("Title"))
    print("Authors:", doc.metadata.get("Authors"))
    print("Published:", doc.metadata.get("Published"))
    print("Entry ID:", doc.metadata.get("Entry ID"))

    print("\nContent:")
    print(doc.page_content[:1000])