from extractor import pdf_extractor
from chunking import chunks
from model import load_model
from rag import Rag_index, Retrieve
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def pdf_knowledge(context, query):

    prompt = f"""
You are a PDF Knowledge Assistant.

Document Context:
{context}

User Question:
{query}

Instructions:
1. Answer using the provided document context.
2. Do not generate information that is not present in the document.
3. If the answer is unavailable, clearly say:
   "Sorry, the requested information is not available in this document."
4. If the question is unrelated to the document, explain politely.
5. Give clear and easy-to-understand answers.

Provide the final answer:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content


def validate_pdf(pdf):

    if not os.path.exists(pdf):
        raise FileNotFoundError("PDF file does not exist.")

    if not pdf.lower().endswith(".pdf"):
        raise ValueError("Please provide a valid PDF file.")

    if os.path.getsize(pdf) == 0:
        raise ValueError("PDF file is empty.")

    text = pdf_extractor(pdf)

    if not text or not text.strip():
        raise ValueError("PDF is corrupted or contains no extractable text.")

    return text


# Main RAG Pipeline

pdf = "test.pdf"
query = "What is this document about?"

try:

    # Extract and validate PDF
    p1 = validate_pdf(pdf)
    print("PDF extracted successfully!")

    # Create chunks
    p2 = chunks(p1)

    if not p2:
        raise ValueError("No chunks generated from PDF.")

    print("Text chunking completed!")

    # Load embedding model and FAISS
    model, faiss = load_model()
    print("Embedding model loaded!")

    # Create FAISS index
    i1 = Rag_index(p2, model, faiss)
    print("FAISS index created!")

    # Retrieve relevant chunks
    c1 = Retrieve(query, i1, p2, model, faiss)
    print("Relevant context retrieved!")

    # Generate answer
    answer = pdf_knowledge(c1, query)

    print("\nAI Response:")
    print(answer)

except FileNotFoundError as e:
    print("File Error:", e)

except ValueError as e:
    print("Validation Error:", e)

except Exception as e:
    print("Unexpected Error:", e)