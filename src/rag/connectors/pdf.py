from langchain_community.document_loaders import PyPDFLoader

from rag.connectors.base import BaseConnector


class PDFConnector(BaseConnector):
    def load(self, source_config: dict) -> list:
        path = source_config["path"]
        loader = PyPDFLoader(path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = source_config.get("source", path)
            doc.metadata["connector"] = "pdf"
            doc.metadata["page"] = doc.metadata.get("page", 0)
        from rag.cleaner import clean_documents
        return clean_documents(docs)