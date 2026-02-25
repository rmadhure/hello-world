#!/usr/bin/env python3
"""Convert a PDF or image file to an Obsidian-compatible markdown note using Claude's vision API."""

import argparse
import base64
import io
import json
import os
import sys
from datetime import date
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pdf2image import convert_from_path
from PIL import Image

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".tiff", ".tif", ".bmp"}
SUPPORTED_EXTS = {".pdf"} | SUPPORTED_IMAGE_EXTS
MAX_IMAGES_PER_REQUEST = 20
MODEL = "claude-sonnet-4-6"

EXTRACTION_PROMPT = """\
You are a document text extraction assistant. Examine the provided document page image(s) and:

1. **Extract all text** faithfully and completely. Do not summarize or omit anything.
2. **Preserve structure**: maintain headings, subheadings, bullet/numbered lists, tables, bold/italic emphasis, and paragraph breaks.
3. **Format as markdown**: use proper markdown syntax (# for headings, - for bullets, | for tables, **bold**, *italic*, etc.).
4. If the document contains images or diagrams that cannot be represented as text, describe them briefly in italics (e.g., *[Diagram showing network topology]*).
5. If there are multiple pages, combine them into one continuous document. Use a horizontal rule (---) between pages.

After the full extracted text, respond with a JSON block on its own line in this exact format:

```json
{"title": "A concise descriptive title for this document", "tags": ["tag1", "tag2", "tag3"]}
```

The tags should be 3-5 lowercase, relevant Obsidian-style tags (no # prefix) that categorize the document's content.

IMPORTANT: Output the full markdown content FIRST, then the JSON block at the very end."""


def load_config():
    """Load configuration from .env file and environment variables."""
    load_dotenv()
    return {
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "vault_path": os.getenv("OBSIDIAN_VAULT_PATH"),
    }


def parse_args():
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert a PDF or image file to an Obsidian markdown note using Claude's vision API.",
        epilog="Requires ANTHROPIC_API_KEY set in .env or environment. Requires poppler-utils for PDF support.",
    )
    parser.add_argument(
        "input_file",
        type=str,
        help="Path to the PDF or image file to process",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (overrides OBSIDIAN_VAULT_PATH from .env)",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Output markdown filename without extension (default: derived from input filename)",
    )
    return parser.parse_args()


def validate_input(file_path):
    """Validate that the input file exists and has a supported extension."""
    path = Path(file_path)
    if not path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)
    if path.suffix.lower() not in SUPPORTED_EXTS:
        supported = ", ".join(sorted(SUPPORTED_EXTS))
        print(f"Error: Unsupported file type '{path.suffix}'.", file=sys.stderr)
        print(f"Supported types: {supported}", file=sys.stderr)
        sys.exit(1)
    return path


def image_to_base64(img, fmt="PNG"):
    """Convert a PIL Image to a base64-encoded string."""
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return base64.standard_b64encode(buffer.getvalue()).decode("utf-8")


def file_to_images(file_path):
    """Convert a PDF or image file to a list of (base64_data, media_type) tuples.

    For PDFs, each page becomes a separate image. For image files, the single
    image is returned. All images are converted to PNG for consistency.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        print(f"Converting PDF pages to images...")
        pil_images = convert_from_path(str(path), dpi=200)
        print(f"  Found {len(pil_images)} page(s)")
        images = []
        for i, img in enumerate(pil_images, 1):
            print(f"  Processing page {i}/{len(pil_images)}...")
            b64 = image_to_base64(img, "PNG")
            images.append((b64, "image/png"))
        return images
    else:
        print(f"Loading image file...")
        img = Image.open(str(path))
        # Convert to RGB if necessary (e.g., RGBA, palette mode)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        b64 = image_to_base64(img, "PNG")
        return [(b64, "image/png")]


def extract_text(client, images):
    """Send images to Claude's vision API and extract text with metadata.

    Returns a dict with keys: title, tags, content.
    If there are more than MAX_IMAGES_PER_REQUEST images, they are sent in
    batches and the results are concatenated.
    """
    # Split images into batches
    batches = []
    for i in range(0, len(images), MAX_IMAGES_PER_REQUEST):
        batches.append(images[i : i + MAX_IMAGES_PER_REQUEST])

    all_content_parts = []
    title = None
    all_tags = []

    for batch_idx, batch in enumerate(batches):
        if len(batches) > 1:
            print(f"  Sending batch {batch_idx + 1}/{len(batches)} ({len(batch)} pages)...")
        else:
            print(f"  Sending {len(batch)} page(s) to Claude...")

        # Build the message content: one image block per page, then the text prompt
        content = []
        for b64_data, media_type in batch:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": b64_data,
                    },
                }
            )

        prompt = EXTRACTION_PROMPT
        if len(batches) > 1:
            prompt += f"\n\nNote: This is batch {batch_idx + 1} of {len(batches)} from a larger document."
            if batch_idx > 0:
                prompt += " Continue from where the previous batch left off."

        content.append({"type": "text", "text": prompt})

        response = client.messages.create(
            model=MODEL,
            max_tokens=8192,
            messages=[{"role": "user", "content": content}],
        )

        response_text = response.content[0].text

        # Parse the response: markdown content followed by a JSON block
        extracted = parse_response(response_text)
        all_content_parts.append(extracted["content"])

        # Use title from first batch, collect all tags
        if title is None:
            title = extracted["title"]
        all_tags.extend(extracted["tags"])

    # Deduplicate tags while preserving order
    seen = set()
    unique_tags = []
    for tag in all_tags:
        if tag not in seen:
            seen.add(tag)
            unique_tags.append(tag)

    combined_content = "\n\n---\n\n".join(all_content_parts) if len(all_content_parts) > 1 else all_content_parts[0]

    return {
        "title": title,
        "tags": unique_tags[:7],  # Cap at 7 tags
        "content": combined_content,
    }


def parse_response(response_text):
    """Parse Claude's response into content, title, and tags.

    Expects markdown text followed by a JSON block at the end.
    """
    title = "Untitled Document"
    tags = []
    content = response_text

    # Try to find and parse the JSON block at the end
    # Look for ```json ... ``` block
    json_start = response_text.rfind("```json")
    if json_start != -1:
        json_end = response_text.find("```", json_start + 7)
        if json_end != -1:
            json_str = response_text[json_start + 7 : json_end].strip()
            content = response_text[:json_start].strip()
            try:
                metadata = json.loads(json_str)
                title = metadata.get("title", title)
                tags = metadata.get("tags", tags)
            except json.JSONDecodeError:
                pass  # Fall back to defaults
    else:
        # Try to find a raw JSON object at the end
        last_brace = response_text.rfind("}")
        if last_brace != -1:
            # Search backwards for the opening brace
            search_start = max(0, last_brace - 500)
            first_brace = response_text.rfind("{", search_start, last_brace + 1)
            if first_brace != -1:
                json_str = response_text[first_brace : last_brace + 1]
                try:
                    metadata = json.loads(json_str)
                    if "title" in metadata or "tags" in metadata:
                        title = metadata.get("title", title)
                        tags = metadata.get("tags", tags)
                        content = response_text[:first_brace].strip()
                except json.JSONDecodeError:
                    pass

    return {"title": title, "tags": tags, "content": content}


def build_markdown(extracted, source_filename, page_count):
    """Assemble the final markdown string with YAML frontmatter."""
    title = extracted["title"]
    tags = extracted["tags"]
    content = extracted["content"]

    # Build YAML frontmatter
    tags_yaml = "\n".join(f"  - {tag}" for tag in tags)
    frontmatter = f"""---
title: "{title}"
source: "{source_filename}"
date_created: {date.today().isoformat()}
page_count: {page_count}
tags:
{tags_yaml}
---"""

    return f"{frontmatter}\n\n# {title}\n\n{content}\n"


def save_markdown(content, output_dir, filename):
    """Write the markdown content to a file in the output directory."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Sanitize filename: remove characters that are problematic in file systems
    safe_filename = "".join(c for c in filename if c not in r'<>:"/\|?*').strip()
    if not safe_filename:
        safe_filename = "extracted_document"

    file_path = out_path / f"{safe_filename}.md"

    # Avoid overwriting: append a number if the file already exists
    if file_path.exists():
        counter = 1
        while True:
            file_path = out_path / f"{safe_filename}_{counter}.md"
            if not file_path.exists():
                break
            counter += 1

    file_path.write_text(content, encoding="utf-8")
    return file_path


def main():
    config = load_config()
    args = parse_args()

    # Validate input file
    input_path = validate_input(args.input_file)

    # Determine output directory
    output_dir = args.output_dir or config["vault_path"]
    if not output_dir:
        print(
            "Error: No output directory specified.\n"
            "Set OBSIDIAN_VAULT_PATH in your .env file or use --output-dir.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Validate API key
    api_key = config["api_key"]
    if not api_key:
        print(
            "Error: ANTHROPIC_API_KEY not set.\n"
            "Add it to your .env file or set it as an environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Determine output filename
    output_filename = args.filename or input_path.stem

    print(f"Processing: {input_path.name}")
    print(f"Output dir: {output_dir}")
    print()

    # Step 1: Convert file to images
    print("[1/3] Converting file to images...")
    images = file_to_images(str(input_path))
    page_count = len(images)
    print()

    # Step 2: Extract text via Claude
    print("[2/3] Extracting text with Claude...")
    client = anthropic.Anthropic(api_key=api_key)
    try:
        extracted = extract_text(client, images)
    except anthropic.APIError as e:
        print(f"\nError: Claude API request failed: {e}", file=sys.stderr)
        sys.exit(1)
    print()

    # Step 3: Build and save markdown
    print("[3/3] Saving markdown note...")
    markdown = build_markdown(extracted, input_path.name, page_count)
    saved_path = save_markdown(markdown, output_dir, output_filename)

    print(f"\nDone! Note saved to: {saved_path}")
    print(f"  Title: {extracted['title']}")
    print(f"  Tags:  {', '.join(extracted['tags'])}")
    print(f"  Pages: {page_count}")


if __name__ == "__main__":
    main()
