from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

loader = TextLoader("genai_and_rag_guide.txt")
documents = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separator=""
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))
print("First chunk size:", len(chunks[0].page_content))
print("First chunk:\n", chunks[0].page_content)