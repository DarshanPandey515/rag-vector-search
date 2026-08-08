import re
import unicodedata


def clean_text(text: str) -> str:
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    text = unicodedata.normalize("NFKC", text)
    return text.strip()


def clean_documents(docs):
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    return docs