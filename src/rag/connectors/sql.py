from langchain_core.documents import Document
from sqlalchemy import create_engine, text

from rag.connectors.base import BaseConnector


class SQLConnector(BaseConnector):
    def load(self, source_config: dict) -> list[Document]:
        url = source_config["connection_string"]
        query = source_config["query"]

        docs = []
        engine = create_engine(url)
        try:
            with engine.connect() as conn:
                rows = conn.execute(text(query))
                keys = list(rows.keys())
                for row in rows:
                    block = "\n".join(f"{key}: {value}" for key, value in zip(keys, row))
                    docs.append(
                        Document(
                            page_content=block,
                            metadata={
                                "source": source_config.get("source", url),
                                "connector": "sql",
                                "query": query,
                            },
                        )
                    )
        finally:
            engine.dispose()
        return docs