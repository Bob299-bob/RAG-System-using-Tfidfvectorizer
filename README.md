# DocBrain – Healthcare PDF Knowledge Assistant

**DocBrain** is an AI-powered PDF Knowledge Assistant that allows users to upload healthcare-related PDF documents and ask questions based on their content.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate easy-to-understand answers using the Groq LLM API.

## Key Features

- PDF document upload and validation.
- PDF text extraction using PDFPlumber.
- Text chunking using LangChain.
- TF-IDF-based text vectorization.
- FAISS-based similarity search.
- Relevant context retrieval.
- AI-generated answers using Groq.
- Document-based question answering.
- FastAPI REST API integration.
- Lightweight retrieval architecture optimized for limited server resources.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| FastAPI | REST API development |
| PDFPlumber | PDF text extraction |
| LangChain | Text chunking |
| Scikit-learn | TF-IDF vectorization |
| FAISS | Vector similarity search |
| NumPy | Numerical operations |
| Groq API | LLM-based answer generation |
| Uvicorn | ASGI server |
| Render | Cloud deployment |

## Project Architecture

```text
                 User
                   |
                   v
             PDF Upload
                   |
                   v
             FastAPI API
                   |
                   v
             PDF Extraction
              (PDFPlumber)
                   |
                   v
              Text Chunking
               (LangChain)
                   |
                   v
            TF-IDF Vectorization
             (Scikit-learn)
                   |
                   v
              FAISS Index
                   |
                   v
             User Question
                   |
                   v
             TF-IDF Query
                   |
                   v
           Similarity Retrieval
                   |
                   v
          Relevant Document Context
                   |
                   v
                Groq LLM
                   |
                   v
             AI-Generated Answer
```

## Project Structure

```text
Healthcare.AI/
│
├── api.py
├── main.py
├── extractor.py
├── chunking.py
├── model.py
├── rag.py
│
├── requirements.txt
├── .gitignore
├── .env.example
├── README.md
│
└── uploads/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Healthcare.AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
DOCBRAIN_API_KEY=your_docbrain_api_key
```

Never upload your actual `.env` file to GitHub.

### 5. Run the Application

```bash
uvicorn api:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check API status |
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question about the uploaded document |

### API Documentation

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### Upload PDF

```http
POST /upload
Content-Type: multipart/form-data
```

Upload a PDF document using the `file` field.

### Ask a Question

```http
POST /ask
Content-Type: application/json
```

Example request:

```
