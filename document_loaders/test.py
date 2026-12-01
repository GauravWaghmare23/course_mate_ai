from langchain_community.document_loaders import TextLoader

data = TextLoader("genai_and_rag_guide.txt")

document = data.load()

print(document[0])