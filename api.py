
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from extractor import pdf_extractor
from chunking import chunks
from model import load_model
from rag import Rag_index, Retrieve

from groq import Groq
from dotenv import load_dotenv

import os
import shutil
import uuid

# Load environment variables
load_dotenv()

# Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# FastAPI application
app = FastAPI(
    title="DocBrain API",
    description="Healthcare Document AI Assistant",
    version="1.0.0"
)

# CORS configuration (Angular development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Upload directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# RAG state
document_chunks = None
faiss_index = None
embedding_model = None
faiss_module = None
document_name = None


# Request model
class QuestionRequest(BaseModel):
    query: str


# Generate answer using Groq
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


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "DocBrain API is running"
    }


# Upload PDF and create FAISS index
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    global document_chunks
    global faiss_index
    global embedding_model
    global faiss_module
    global document_name

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid PDF file."
        )

    file_path = os.path.join(
        UPLOAD_DIR,
        f"{uuid.uuid4().hex}.pdf"
    )

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        if os.path.getsize(file_path) == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        # Extract PDF text
        extracted_text = pdf_extractor(file_path)

        if not extracted_text or not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="PDF contains no extractable text."
            )

        # Generate chunks
        generated_chunks = chunks(extracted_text)

        if not generated_chunks:
            raise HTTPException(
                status_code=400,
                detail="No chunks generated from PDF."
            )

        # Load embedding model
        model, faiss = load_model()

        # Create FAISS index
        index = Rag_index(
            generated_chunks,
            model,
            faiss
        )

        # Update active document
        document_chunks = generated_chunks
        faiss_index = index
        embedding_model = model
        faiss_module = faiss
        document_name = file.filename

        return {
            "message": "PDF uploaded and indexed successfully.",
            "document": document_name,
            "total_chunks": len(generated_chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        await file.close()


# Ask question from uploaded PDF
@app.post("/ask")
def ask_question(request: QuestionRequest):

    if faiss_index is None or document_chunks is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF before asking questions."
        )

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        # Retrieve relevant document context
        context = Retrieve(
            request.query,
            faiss_index,
            document_chunks,
            embedding_model,
            faiss_module
        )

        # Generate answer
        answer = pdf_knowledge(
            context,
            request.query
        )

        return {
            "document": document_name,
            "question": request.query,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
