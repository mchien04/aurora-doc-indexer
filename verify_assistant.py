from __future__ import annotations

import argparse
import sys

from google import genai
from google.genai import types

from src.config import VERBATIM_SYSTEM_PROMPT, load_settings
from src.uploader import GeminiVectorStoreUploader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sanity-check the OptiBot Gemini Assistant using the File Search Store."
    )
    parser.add_argument(
        "--question",
        default="How do I add a YouTube video?",
        help="Customer support question to ask OptiBot.",
    )
    args = parser.parse_args(argv)

    settings = load_settings(require_api_key=True)
    uploader = GeminiVectorStoreUploader(settings)
    store_name, display_name = uploader.ensure_store()

    client = genai.Client(api_key=settings.api_key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=args.question,
        config=types.GenerateContentConfig(
            system_instruction=VERBATIM_SYSTEM_PROMPT,
            temperature=0.1,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[store_name],
                    )
                )
            ],
        ),
    )

    print(f"Store: {display_name} ({store_name})")
    print(f"Question: {args.question}\n")
    print("--- OptiBot Reply ---")
    print(response.text or "(No text returned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
