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

similarity_retriever = vector_stores.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("\n===== Similarity search result =====\n\n")

similarity_docs = similarity_retriever.invoke("What is embeddings?")

for doc in similarity_docs:
    print(doc.page_content)
    

mmr_retriever = vector_stores.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3, #   Number of final chunks returned
        "fetch_k": 10, #	Number of candidate chunks considered before MMR selection
        "lambda_mult": 0.5 # 	Balance between relevance and diversity
    }
)

print("\n===== MMR result =====\n\n")

mmr_docs = mmr_retriever.invoke("What is embeddings?")

for doc in mmr_docs:
    print(doc.page_content)
    