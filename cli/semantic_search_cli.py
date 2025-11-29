#!/usr/bin/env python3

import argparse
from lib.semantic_search import (
    verify_model, 
    embed_text, 
    verify_embeddings, 
    embed_query_text,
    DEFAULT_SEARCH_LIMIT,
    semantic_search,
)


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="Verify that the embedding model is loaded")

    embed_parser = subparsers.add_parser( "embed_text", help="embed a single text")
    embed_parser.add_argument("text", type=str, help="Text to embed")

    query_parser = subparsers.add_parser("embedquery", help="Embed a query text")
    query_parser.add_argument("query", type=str, help="Query text to embed")

    search_parser = subparsers.add_parser("search", help="search a query text")
    search_parser.add_argument("query", type=str, help="Query text to embed")
    search_parser.add_argument("--limit", type=int, nargs='?', default=DEFAULT_SEARCH_LIMIT, help="Limit the number of search results")



    subparsers.add_parser("verify_embeddings", help="Verify embeddings for the movie dataset")
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)

        case "search":
            semantic_search(args.query, limit=args.limit)

        case "verify_embeddings":
            verify_embeddings()
        
        
        case _:
            parser.print_help()
        

if __name__ == "__main__":
    main()