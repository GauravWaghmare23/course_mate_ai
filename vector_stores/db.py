from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("rag_and_agentic_ai_detailed_guide.pdf")

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = text_splitter.split_documents(docs)

print("Total chunks:", len(chunks))

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vector_stores = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db",
    collection_name="rag_guide"
)

query = "What is Embeddings"

results = vector_stores.similarity_search(query,k=5)

# for i,result in enumerate(results):
#     print(f"\nResult {i + 1}")
#     print("Metadata:", result.metadata)
#     print("Content:", result.page_content)

