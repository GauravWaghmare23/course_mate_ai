from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

loader = TextLoader("document_loaders/genai_and_rag_guide.txt")
documents = loader.load()

document_text = "\n\n".join(
    document.page_content for document in documents
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful document-based AI assistant.

        Answer questions using the provided document.
        If the answer is not available in the document,
        clearly mention that.

        Explain technical concepts in simple language.

        Document context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.3
)

chain = prompt | llm | StrOutputParser()

chat_history = []

print("\nDocument Chatbot Started!")
print("Type 'exit' or 'quit' to stop.")

while True:
    human_prompt = input("\nYou: ")

    if human_prompt.lower().strip() in ["exit", "quit"]:
        print("Chatbot: Goodbye!")
        break

    response = chain.invoke({
        "context": document_text,
        "chat_history": chat_history,
        "question": human_prompt
    })

    print(f"\nAI: {response}")

    chat_history.append(("human", human_prompt))
    chat_history.append(("ai", response))