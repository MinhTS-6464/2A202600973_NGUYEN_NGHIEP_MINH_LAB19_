"""Load and clean the LAB19 text corpus.

The source files are expected to contain these sections:

    Query: ...
    Title: ...
    Link: ...
    Snippet: ...

    Full Content:
    ...

Run from the project root:

    python src/load_documents.py

The default output is ``data/documents.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "dataset" / "dataset"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "documents.json"

SECTION_PATTERN = re.compile(
    r"\A\s*Query:\s*(?P<query>.*?)\r?\n"
    r"Title:\s*(?P<title>.*?)\r?\n"
    r"Link:\s*(?P<link>.*?)\r?\n"
    r"Snippet:\s*(?P<snippet>.*?)\r?\n"
    r"\s*Full Content:\s*(?P<content>.*)\Z",
    flags=re.DOTALL,
)

MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "â€™", "â€œ", "â€˜", "Ă", "ðŸ")

# Only remove lines that are clearly website-interface boilerplate. Keeping this
# list conservative reduces the risk of deleting useful source evidence.
BOILERPLATE_LINE_PATTERNS = (
    re.compile(r"^we use cookies\b", re.IGNORECASE),
    re.compile(r"^accept (all )?cookies$", re.IGNORECASE),
    re.compile(r"^cookie policy$", re.IGNORECASE),
    re.compile(r"^privacy policy$", re.IGNORECASE),
    re.compile(r"^terms (of use|and conditions)$", re.IGNORECASE),
    re.compile(r"^join our mailing list\b", re.IGNORECASE),
    re.compile(r"^sign (in|up)$", re.IGNORECASE),
    re.compile(r"^new to linkedin\?\s*join now$", re.IGNORECASE),
    re.compile(r"^or$", re.IGNORECASE),
)


def natural_document_number(path: Path) -> tuple[int, str]:
    """Return a stable numeric sort key for names such as doc_2.txt."""
    match = re.search(r"(\d+)", path.stem)
    number = int(match.group(1)) if match else sys.maxsize
    return number, path.name.lower()


def mojibake_score(text: str) -> int:
    """Estimate how much common UTF-8-as-Latin-1 corruption text contains."""
    return sum(text.count(marker) for marker in MOJIBAKE_MARKERS)


def repair_mojibake(text: str) -> str:
    """Repair common mojibake only when the candidate is clearly better."""
    if not text or mojibake_score(text) == 0:
        return text

    candidates = [text]
    current = text

    # Some files contain one or two layers of UTF-8 decoded as Latin-1.
    for _ in range(2):
        try:
            current = current.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        candidates.append(current)

    return min(candidates, key=mojibake_score)


def normalize_inline_text(text: str) -> str:
    """Normalize a one-line metadata field."""
    text = repair_mojibake(text)
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip()


def is_boilerplate_line(line: str) -> bool:
    normalized = re.sub(r"\s+", " ", line).strip()
    return any(pattern.search(normalized) for pattern in BOILERPLATE_LINE_PATTERNS)


def clean_content(text: str) -> str:
    """Apply conservative cleanup while preserving evidence-bearing text."""
    text = repair_mojibake(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufeff", "")

    cleaned_lines: list[str] = []
    previous_nonempty: str | None = None

    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()

        if line and is_boilerplate_line(line):
            continue

        # Remove immediately repeated navigation/footer lines.
        if line and previous_nonempty == line:
            continue

        if line:
            cleaned_lines.append(line)
            previous_nonempty = line
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")

    content = "\n".join(cleaned_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", content)


def parse_source_file(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Parse one source file and return its record plus validation warnings."""
    warnings: list[str] = []

    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        warnings.append("Invalid UTF-8 bytes were replaced.")

    match = SECTION_PATTERN.match(raw_text)
    if not match:
        raise ValueError(
            "File does not match the expected Query/Title/Link/Snippet/"
            "Full Content format."
        )

    fields = match.groupdict()
    query = normalize_inline_text(fields["query"])
    title = normalize_inline_text(fields["title"])
    url = normalize_inline_text(fields["link"])
    snippet = normalize_inline_text(fields["snippet"])
    content = clean_content(fields["content"])

    if not query:
        warnings.append("Query is empty.")
    if not title:
        warnings.append("Title is empty.")
    if not url:
        warnings.append("URL is empty.")
    elif not re.match(r"^https?://", url, flags=re.IGNORECASE):
        warnings.append("URL does not start with http:// or https://.")
    if not content:
        warnings.append("Full content is empty after cleaning.")
    elif len(content) < 200:
        warnings.append("Full content is very short and may be low quality.")

    record = {
        "document_id": path.stem,
        "source_file": path.name,
        "query": query,
        "title": title,
        "url": url,
        "snippet": snippet,
        "text": content,
        "character_count": len(content),
        "word_count": len(content.split()),
    }
    return record, warnings


def load_documents(input_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load all TXT files from a corpus directory."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    paths = sorted(input_dir.glob("*.txt"), key=natural_document_number)
    if not paths:
        raise FileNotFoundError(f"No .txt files found in: {input_dir}")

    documents: list[dict[str, Any]] = []
    all_warnings: list[str] = []

    for path in paths:
        try:
            document, warnings = parse_source_file(path)
        except (OSError, ValueError) as exc:
            all_warnings.append(f"{path.name}: ERROR: {exc}")
            continue

        documents.append(document)
        all_warnings.extend(f"{path.name}: {warning}" for warning in warnings)

    return documents, all_warnings


def save_documents(documents: list[dict[str, Any]], output_file: Path) -> None:
    """Write records as readable UTF-8 JSON."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load and clean the LAB19 TXT corpus into JSON."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing TXT files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output JSON file (default: {DEFAULT_OUTPUT_FILE})",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error if any file cannot be parsed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        documents, warnings = load_documents(args.input_dir.resolve())
        save_documents(documents, args.output.resolve())
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    total_words = sum(document["word_count"] for document in documents)
    total_characters = sum(document["character_count"] for document in documents)

    print(f"Loaded documents : {len(documents)}")
    print(f"Total words      : {total_words:,}")
    print(f"Total characters : {total_characters:,}")
    print(f"Output            : {args.output.resolve()}")

    if warnings:
        print(f"Warnings          : {len(warnings)}")
        for warning in warnings:
            print(f"  - {warning}")

    if args.strict and any("ERROR:" in warning for warning in warnings):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
