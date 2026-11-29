from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from text_extractor import extract_text

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

response = llm.invoke("Hello Gemini! Is my API working?")

print(extract_text(response))
