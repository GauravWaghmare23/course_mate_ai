from langchain_text_splitters import TokenTextSplitter
from langchain_community.document_loaders import TextLoader

loader = TextLoader("genai_and_rag_guide.txt")
documents = loader.load()

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=5
)

chunks = splitter.split_text(documents[0].page_content)

for i,chunk in enumerate(chunks):
    print(f"\n chunk {i+1}:{chunk}")
    