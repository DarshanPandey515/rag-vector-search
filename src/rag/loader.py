from langchain_core.documents import Document

from rag.config import get_settings
from rag.connectors import ConnectorRegistry


def load_all_sources(settings=None) -> list[Document]:
    settings = settings or get_settings()
    docs: list[Document] = []
    for source in settings.sources:
        connector = ConnectorRegistry.create(source["type"])
        docs.extend(connector.load(source))
    return docs