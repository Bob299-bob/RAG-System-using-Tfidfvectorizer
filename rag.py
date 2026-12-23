
import numpy as np


def Rag_index(pdf_chunk, model, faiss):

    # Convert PDF chunks into TF-IDF vectors
    pdf_embedding = model.fit_transform(pdf_chunk).toarray()

    pdf_embedding = np.asarray(
        pdf_embedding,
        dtype=np.float32
    )

    # Normalize vectors
    faiss.normalize_L2(pdf_embedding)

    # Create FAISS index
    index = faiss.IndexFlatIP(pdf_embedding.shape[1])

    index.add(pdf_embedding)

    return index


def Retrieve(query, index, pdf_chunk, model, faiss):

    # Convert question into TF-IDF vector
    query_embedding = model.transform([query]).toarray()

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Search relevant chunks
    k = min(5, len(pdf_chunk))

    distance, indices = index.search(query_embedding, k)

    relevant_chunks = []

    for idx in indices[0]:

        if idx >= 0:
            relevant_chunks.append(pdf_chunk[idx])

    return "\n\n".join(relevant_chunks)
