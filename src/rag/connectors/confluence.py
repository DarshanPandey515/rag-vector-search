import os
import re
from html import unescape

import requests
from langchain_core.documents import Document

from rag.connectors.base import BaseConnector


class ConfluenceConnector(BaseConnector):
    def load(self, source_config: dict) -> list[Document]:
        base = source_config.get("url") or os.getenv("CONFLUENCE_URL")
        space = source_config.get("space") or os.getenv("CONFLUENCE_SPACE")
        if not base or not space:
            raise ValueError("Confluence connector requires CONFLUENCE_URL and CONFLUENCE_SPACE")

        session = requests.Session()
        session.auth = auth()

        docs = []
        start, limit = 0, 50
        while True:
            resp = session.get(
                f"{base}/rest/api/content",
                params={
                    "spaceKey": space,
                    "start": start,
                    "limit": limit,
                    "expand": "body.storage",
                },
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            results = payload.get("results", [])
            if not results:
                break
            for page in results:
                html = page.get("body", {}).get("storage", {}).get("value", "")
                docs.append(
                    Document(
                        page_content=strip_html(html),
                        metadata={
                            "source": source_config.get("source", "confluence"),
                            "connector": "confluence",
                            "title": page.get("title", ""),
                            "url": page.get("_links", {}).get("webui", ""),
                        },
                    )
                )
            start += limit
            if start >= payload.get("size", start):
                break
        return docs


def auth():
    token = os.getenv("CONFLUENCE_API_TOKEN")
    email = os.getenv("CONFLUENCE_EMAIL")
    if not (token and email):
        raise ValueError("Confluence needs CONFLUENCE_EMAIL + CONFLUENCE_API_TOKEN in .env")
    return email, token


def strip_html(html: str) -> str:
    text = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()