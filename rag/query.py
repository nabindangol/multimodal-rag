"""Command-line query: python -m rag.query "your question" [-k 8] [--modality pdf] [--no-answer]"""
import argparse

from . import answer


def main() -> None:
    p = argparse.ArgumentParser(description="Query the multimodal RAG index")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--modality", choices=["text", "pdf", "image", "audio", "video"])
    p.add_argument("--no-answer", action="store_true", help="only show retrieved chunks")
    args = p.parse_args()

    hits = answer.retrieve(args.question, args.k, args.modality)
    for n, h in enumerate(hits, 1):
        print(f"[{n}] {h['similarity']:.3f}  {answer.describe(h)}")
    if hits and not args.no_answer:
        print("\n" + answer.answer(args.question, hits))


if __name__ == "__main__":
    main()
