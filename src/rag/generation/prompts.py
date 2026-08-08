def build_rag_messages(question, hits):
    context_blocks = []
    for rank, hit in enumerate(hits, start=1):
        source = (hit.get("metadata") or {}).get("source", "?")
        pages = (hit.get("metadata") or {}).get("pages", [])
        page_label = f", pages {pages}" if pages else ""
        text = hit["text"].strip()
        context_blocks.append(f"[Source {rank} ({source}{page_label})]\n{text}")

    context = "\n\n".join(context_blocks)
    system = (
        "You are a precise research assistant. Answer the user's question "
        "using ONLY the provided context blocks. Be comprehensive: mention "
        "every distinct fact from the context that is relevant, including "
        "alternative options, where things come from, and any caveats stated. "
        "If the question mentions a tool or step, also cover how to get "
        "it and what to do if it is missing, when the context covers this. "
        "Do not invent anything outside the context. If the context does not "
        "contain the answer, say so explicitly. Cite each source block "
        "(e.g. [Source 1]) when you use it."
    )
    user = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    return system, user