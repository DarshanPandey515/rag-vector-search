import config
from langchain_community.document_loaders import PyPDFLoader


def load_pdf():
    loader = PyPDFLoader(config.PDF_PATH)
    docs = loader.load()

    for doc in docs:
        doc.page_content = doc.page_content.replace("\n", " ")

    return docs
