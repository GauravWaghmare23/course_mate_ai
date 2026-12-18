
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# 1. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

# 2. Create a larger document collection
documents = [
    """
    Machine learning is a branch of artificial intelligence.
    It allows computers to learn patterns from data without
    being explicitly programmed. Common applications include
    spam detection, recommendation systems and fraud detection.
    """,

    """
    Deep learning is a subset of machine learning that uses
    artificial neural networks with multiple layers. It is
    commonly used in image recognition, speech recognition,
    natural language processing and autonomous vehicles.
    """,

    """
    Python is a popular programming language used in data
    science, artificial intelligence and web development.
    Libraries such as NumPy, Pandas, Matplotlib and Scikit-learn
    make Python useful for data analysis and machine learning.
    """,

    """
    A database is an organized collection of data.
    SQL databases store information in tables consisting
    of rows and columns. Examples include MySQL, PostgreSQL
    and SQLite. Databases help applications store and retrieve
    information efficiently.
    """,

    """
    Neural networks are computing systems inspired by the
    human brain. They consist of interconnected artificial
    neurons arranged in layers. Each connection has a weight,
    and training adjusts these weights to reduce prediction
    errors.
    """,

    """
    Natural language processing, also called NLP, is a field
    of artificial intelligence that focuses on understanding
    and processing human language. Applications include
    chatbots, language translation, sentiment analysis and
    text summarization.
    """,

    """
    A vector database stores data as numerical vectors.
    These vectors represent semantic information about text,
    images or other data. Vector databases support similarity
    search and are commonly used in retrieval augmented
    generation systems.
    """,

    """
    Retrieval augmented generation, also called RAG, combines
    information retrieval with large language models.
    First, relevant documents are retrieved from a knowledge
    base. Then those documents are provided as context to
    an LLM, which generates an answer based on the context.
    """,

    """
    Overfitting occurs when a machine learning model learns
    the training data too closely, including noise and
    unnecessary details. As a result, it performs well on
    training data but poorly on unseen data. Regularization,
    cross-validation and more training data can help reduce
    overfitting.
    """,

    """
    Computer vision is a field of artificial intelligence
    that enables computers to understand images and videos.
    Applications include face detection, object recognition,
    medical image analysis and self-driving vehicles.
    """
]

# 3. Multiple questions
questions = [
    "How does a computer learn from data without being explicitly programmed?",

    "What is the difference between machine learning and deep learning?",

    "Which technology helps an LLM retrieve information from external documents before generating an answer?",

    "Why might a machine learning model perform well during training but poorly on new data?",

    "Which Python libraries are useful for analyzing datasets?"
]

# 4. Generate document embeddings
document_vectors = embeddings.embed_documents(documents)

# 5. Generate embeddings for all questions
query_vectors = embeddings.embed_documents(questions)

# 6. Calculate similarity matrix
scores = cosine_similarity(
    query_vectors,
    document_vectors
)

# 7. Find best matching documents for every question
for q in range(len(questions)):

    best_score = -1
    best_document = ""

    print("\n" + "=" * 70)
    print("QUESTION:", questions[q])
    print("=" * 70)

    for d in range(len(documents)):

        score = scores[q][d]

        print(f"Document {d + 1}: {score:.4f}")

        if score > best_score:
            best_score = score
            best_document = documents[d]

    print("\nBEST MATCHING DOCUMENT:")
    print(best_document.strip())

    print("\nBEST SIMILARITY SCORE:", round(best_score, 4))

    # 8. Retrieve Top 3 documents
    top_k = 3

    top_indices = scores[q].argsort()[::-1][:top_k]

    print("\nTOP 3 MATCHING DOCUMENTS:")

    for rank, index in enumerate(top_indices, start=1):
        print(f"\n{rank}. Document {index + 1}")
        print("Similarity:", round(scores[q][index], 4))
        print(documents[index].strip())
