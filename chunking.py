
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


def chunks(file):

    pdf_chunk = splitter.split_text(file)

    return pdf_chunk
