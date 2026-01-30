

import argparse
import mimetypes
import os
from pathlib import Path

from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

SYSTEM_PROMPT = """
Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary
""".strip()

def load_image_bytes(image_path: Path) -> tuple[bytes, str]:
    """Read image in binary mode and infer MIME type."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_type, _ = mimetypes.guess_type(image_path)
    mime_type = mime_type or "image/jpeg"

    return image_bytes, mime_type

def rewrite_query_with_image(
    image_path: Path,
    query: str,
    model: str = "gemini-1.5-pro",
) -> str:
    # Load image
    image_bytes, mime_type = load_image_bytes(image_path)

    # Init Gemini client
    client = genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY")
    )

    # Build request
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=SYSTEM_PROMPT),
                    types.Part(
                        inline_data=types.Blob(
                            data=image_bytes,
                            mime_type=mime_type,
                        )
                    ),
                    types.Part(
                        text=f"Original query:\n{query}\n\nRewrite the query based on the image."
                    ),
                ],
            )
        ],
    )

    return response


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite a text query based on an image"
    )
    parser.add_argument("--image", required=True,help="Path to the image file" )
    parser.add_argument(        "--query", required=True, help="Text query to rewrite based on the image")

    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")


    response =  rewrite_query_with_image(
        image_path=image_path,
        query=args.query,
        model=os.environ.get("GEMINI_MODEL", "gemini-1.5-pro"),
    )

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")






if __name__ == "__main__":
    main()