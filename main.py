from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv()

loader = PyPDFLoader("rag_and_agentic_ai_detailed_guide.pdf")
docs = loader.load()

print("Total Pages:", len(docs))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = text_splitter.split_documents(docs)

print("Total chunks:", len(chunks))

embedding_model = ChatGoogleGenerativeAI(
    model="gemini-embedding-001"
)

vector_stores = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db",
    collection_name="rag_guide"
)

print("\nCourse mate ai vector database created!!!")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful document-based AI assistant. Answer questions using the provided document. If the answer is not available in the document, clearly mention that. Explain technical concepts in simple language. Document context:{context}"
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.3
)
