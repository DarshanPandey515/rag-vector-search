import os

from groq import Groq

from rag.cache import cached
from rag.config import get_settings


def client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set")
    return Groq(api_key=api_key)


@cached
def complete(user: str, system: str | None = None, settings=None) -> str:
    settings = settings or get_settings()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    response = client().chat.completions.create(
        model=settings.llm_model,
        messages=messages,
    )
    return response.choices[0].message.content