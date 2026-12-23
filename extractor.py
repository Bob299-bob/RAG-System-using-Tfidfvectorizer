import pdfplumber

def pdf_extractor(file):
    pdf_text=''
    with pdfplumber.open(file) as file:
        for page in file.pages:
            page_text=page.extract_text()
            if page_text:
                pdf_text+=page_text+"\n"
    return pdf_text