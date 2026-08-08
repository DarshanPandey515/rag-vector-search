from abc import ABC, abstractmethod
from langchain_core.documents import Document


class BaseConnector(ABC):
    @abstractmethod
    def load(self, source_config: dict) -> list[Document]:
        raise NotImplementedError


class ConnectorRegistry:
    handlers: dict[str, BaseConnector] = {}

    @classmethod
    def register(cls, name: str, connector: BaseConnector) -> None:
        cls.handlers[name] = connector

    @classmethod
    def create(cls, name: str) -> BaseConnector:
        connector = cls.handlers.get(name)
        if connector is None:
            raise ValueError(f"Unknown connector type: {name!r} (registered: {sorted(cls.handlers)})")
        return connector