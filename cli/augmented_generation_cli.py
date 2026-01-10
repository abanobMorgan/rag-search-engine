import argparse
from lib.augmented_generation import (
    rag_command,
    summarize_command,
    citations_command,
    question_command,
)

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    
    summarize_parser = subparsers.add_parser(
        "summarize", help="Perform RAG (search + summarize answer)"
    )
    summarize_parser.add_argument("query", type=str, help="Search query for RAG")
    summarize_parser.add_argument("--limit", type=int, default=5, help="Number of results to return (default=5)")
    
    
        
    citations_parser = subparsers.add_parser(
        "citations", help="Perform RAG (search + citations answer)"
    )
    citations_parser.add_argument("query", type=str, help="Search query for RAG")
    citations_parser.add_argument("--limit", type=int, default=5, help="Number of results to return (default=5)")

    question_parser = subparsers.add_parser(
        "question", help="Perform RAG (search + question answer)"
    )
    question_parser.add_argument("question", type=str, help="Question for RAG")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of results to return (default=5)")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            # do RAG stuff here
            results = rag_command(query)
            print("Search Results:")
            for document in results["search_results"]:
                print(f"  - {document['title']}")

            print("\nRAG Response:")
            print(results["answer"])

        case "summarize":
            query = args.query
            # do RAG stuff here
            results = summarize_command(query, args.limit)
            print("Search Results:")
            for document in results["search_results"]:
                print(f"  - {document['title']}")

            print("\nLLM Summary:")
            print(results["summary"])
        case "citations":
            query = args.query
            # do RAG stuff here
            results = citations_command(query, args.limit)
            print("Search Results:")
            for document in results["search_results"]:
                print(f"  - {document['title']}")

            print("\nLLM Answer:")
            print(results["citations"])
        case "question":
            question = args.question
            # do RAG stuff here
            results = question_command(question, args.limit)
            print("Search Results:")
            for document in results["search_results"]:
                print(f"  - {document['title']}")

            print("\nLLM Answer:")
            print(results["answer"])

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()