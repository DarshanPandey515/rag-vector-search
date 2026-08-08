from rag.connectors.base import BaseConnector, ConnectorRegistry
from rag.connectors.confluence import ConfluenceConnector
from rag.connectors.pdf import PDFConnector
from rag.connectors.sql import SQLConnector

ConnectorRegistry.register("pdf", PDFConnector())
ConnectorRegistry.register("sql", SQLConnector())
ConnectorRegistry.register("confluence", ConfluenceConnector())