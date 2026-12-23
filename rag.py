
import numpy as np
def Rag_index(pdf_chunk,model,faiss):
    pdf_embedding=model.encode(pdf_chunk).astype('float32')
    faiss.normalize_L2(pdf_embedding)
    index=faiss.IndexFlatIP(pdf_embedding.shape[1])
    index.add(pdf_embedding)
    return index

def Retrieve(query,index,pdf_chunk,model,faiss):
    chunks=[]
    query_embedding=model.encode([query]).astype('float32')
    faiss.normalize_L2(query_embedding)
    distance,indices=index.search(query_embedding,k=min (5,len(pdf_chunk)))
    for idx in indices[0]:
        chunks.append(pdf_chunk[idx])
    return chunks