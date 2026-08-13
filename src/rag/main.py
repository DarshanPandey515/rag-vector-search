import argparse
import sys

from rag.config import get_settings
from rag.observability import Tracer


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag", description="Hybrid RAG pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("index", help="build/refresh the search index")
    p_query = sub.add_parser("query", help="answer a question")
    p_query.add_argument("question", nargs="?", default=None)
    p_run = sub.add_parser("run", help="index then answer")
    p_run.add_argument("question", nargs="?", default=None)

    args = parser.parse_args(argv)

    from rag import pipeline

    tracer = Tracer()
    settings = get_settings()

    if args.cmd == "index":
        pipeline.index(settings, tracer)
        
    elif args.cmd in ("query", "run"):
        question = args.question or "what is python?"
        
        if args.cmd == "run":
            answer, _ = pipeline.run(question, settings, tracer)
        else:
            from rag.validation import QueryValidationError

            try:
                answer, _ = pipeline.query(question, settings, tracer)
            
            except QueryValidationError as e:
                print(f"Invalid query: {e}")
                return 1
    
        print(f"\n===============\n\n{answer}\n\n================\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())