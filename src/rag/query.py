import json
import re

from rag.cache import cached
from rag.config import get_settings
from rag.generation import llm


def generate_variants(query: str, settings=None) -> list[str]:
    settings = settings or get_settings()
    variants = [query]

    if settings.enable_query_rewrite:
        variants += ask(query, settings.number_query_variants, "rewrite")
    if settings.enable_query_expansion:
        variants += ask(query, settings.number_query_variants, "expand")

    return dedupe(variants)


@cached
def ask(query: str, n: int, mode: str) -> list[str]:
    if mode == "rewrite":
        instruction = (
            f"Rewrite the user's search query into exactly {n} different "
            "phrasings, each capturing a different surface wording of the "
            "same intent. Reply with a JSON array of strings only."
        )
    else:
        instruction = (
            f"Expand the user's search query with synonyms and related "
            f"terms into exactly {n} distinct queries. Reply with a JSON "
            "array of strings only."
        )

    raw = llm.complete(instruction, system=f"Original query: {query}")
    try:
        raw = re.sub(r"```json|```", "", raw.strip()).strip()
        parsed = json.loads(raw)
        return [str(item) for item in parsed if str(item).strip()]
    except Exception:
        return []


def dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        key = item.strip().lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out