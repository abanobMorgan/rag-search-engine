#!/usr/bin/env python3

import argparse
from lib.semantic_search import (
    verify_model, 
    embed_text, 
    verify_embeddings, 
    embed_query_text,
    DEFAULT_SEARCH_LIMIT,DEFAULT_CHUNK_SIZE,DEFAULT_CHUNK_OVERLAP, DEFAULT_SEMANTIC_CHUNK_SIZE,
    semantic_search,
    chunk_text,
    semantic_chunk_text,
    embed_chunks_command,
    search_chunked_command,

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


    chunk_parser = subparsers.add_parser("chunk", help="chunk a text")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=DEFAULT_CHUNK_SIZE, help="Limit the chunk size of chunking results")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=DEFAULT_CHUNK_OVERLAP, help="Number of words to overlap between chunks")

    chunk_parser = subparsers.add_parser("semantic_chunk", help="chunk a text")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=DEFAULT_SEMANTIC_CHUNK_SIZE, help="Limit the chunk size of chunking results")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=DEFAULT_CHUNK_OVERLAP, help="Number of words to overlap between chunks")
    
    search_chunked_parser = subparsers.add_parser("search_chunked", help="Search using chunked embeddings")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of results to return")


    subparsers.add_parser("embed_chunks", help="Generate embeddings for chunked documents")

    subparsers.add_parser("verify_embeddings", help="Verify embeddings for the movie dataset")
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)

        case "search":
            semantic_search(args.query, limit=args.limit)
        case "chunk":
            chunk_text(text = args.text, chunk_size = args.chunk_size, overlap=args.overlap)
        case "semantic_chunk":
            semantic_chunk_text(text=args.text, max_chunk_size=args.max_chunk_size, overlap=args.overlap)
        case "embed_chunks":
            embeddings = embed_chunks_command()
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "verify_embeddings":
            verify_embeddings()
        case "search_chunked":
            result = search_chunked_command(args.query, args.limit)
            print(f"Query: {result['query']}")
            print("Results:")
            for i, res in enumerate(result["results"], 1):
                print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document']}...")
        
        case _:
            parser.print_help()
        

if __name__ == "__main__":
    main()