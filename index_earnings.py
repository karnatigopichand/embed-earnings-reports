"""Extract Alphabet earnings PDFs and index them in an existing Pinecone index."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone.errors import PineconeError
from pypdf import PdfReader

# These constants identify the expected embedding model and upload batch size.
EMBEDDING_MODEL = "llama-text-embed-v2"
BATCH_SIZE = 50


def passages(text, size, overlap):
    """Prefer a line break near the chunk boundary to keep table rows together."""
    # start and end are character offsets within a single PDF page.
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # rfind searches backward for a line break inside the proposed chunk.
        if end < len(text):
            boundary = text.rfind("\n", start + max(size // 2, overlap), end)
            if boundary >= 0:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            # yield returns one chunk and pauses until the caller asks for another.
            yield chunk
        if end == len(text):
            break
        # Move forward while keeping some characters from the previous chunk.
        start = end - overlap


def read_reports(paths, size, overlap):
    """Return Pinecone records and a fingerprint for this set of reports."""
    records = []
    fingerprints = []
    # enumerate(..., 1) pairs each file with a human-friendly number starting at one.
    for number, path in enumerate(paths, 1):
        pdf = path.read_bytes()
        # SHA-256 gives the PDF bytes a stable fingerprint that changes if the file changes.
        fingerprints.append((path.name, sha256(pdf).hexdigest()))
        before = len(records)
        for page_number, page in enumerate(PdfReader(BytesIO(pdf)).pages, 1):
            # Extract each page separately so citations point to its PDF page.
            text = (page.extract_text(extraction_mode="layout") or "").strip()
            # Each dictionary is one searchable passage with enough metadata to cite its PDF page.
            for chunk, passage in enumerate(passages(text, size, overlap), 1):
                records.append({
                    "_id": f"D{number}-P{page_number}-C{chunk}",
                    "file": path.name,
                    "page": page_number,
                    "chunk": chunk,
                    "text": passage,
                })
        if len(records) == before:
            raise ValueError(f"{path.name} has no extractable text. OCR it before indexing.")
    # Identical files and settings reuse the same namespace and record IDs.
    # Encode the file fingerprints and chunk settings as bytes before hashing them together.
    snapshot = json.dumps([1, size, overlap, fingerprints]).encode()
    return records, sha256(snapshot).hexdigest()[:16]


def show_api_event(label, details):
    """Print a readable summary of one API request or response."""
    print(f"[Pinecone] {label}", flush=True)
    print(json.dumps(details, indent=2, ensure_ascii=False), flush=True)


def upload(index_name, key, namespace, records, *, trace_api=False):
    """Send text to a Pinecone document index with integrated embeddings."""
    with Pinecone(api_key=key) as client:
        # GET describes the existing index by name. It sends no PDF text.
        # The SDK returns a Python object with the data host, readiness, and
        # schema. Each embedded text field defines its model and similarity metric.
        # Trace selected fields rather than logging HTTP headers or credentials.
        if trace_api:
            show_api_event("Request · Describe index", {
                "method": "GET",
                "url": f"https://api.pinecone.io/indexes/{quote(index_name, safe='')}",
                "description": "Find the index host and the field Pinecone embeds.",
            })
        description = client.indexes.describe(index_name)
        fields = description.schema.fields if description.schema else {}
        embedded = [
            (name, field.embed)
            for name, field in fields.items()
            if getattr(field, "embed", None) is not None
        ]
        if trace_api:
            show_api_event("Response · Describe index", {
                "host": description.host,
                "ready": description.status.ready,
                "embedding_fields": {
                    name: {"model": config.model, "dimension": config.dimension, "metric": config.metric}
                    for name, config in embedded
                },
            })
        if not description.status.ready:
            raise ValueError("The Pinecone index is not ready yet.")
        if len(embedded) != 1:
            raise ValueError("Expected a Documents API index with one dense embedding field.")
        text_field, embedding = embedded[0]
        if (embedding.model, embedding.dimension, embedding.metric) != (
            EMBEDDING_MODEL, 1024, "cosine"
        ):
            raise ValueError(f"Expected {EMBEDDING_MODEL}, 1024 dimensions, and cosine on {text_field!r}.")
        if text_field in {"_id", "file", "page", "chunk"}:
            raise ValueError(f"The embedded field {text_field!r} conflicts with citation metadata.")

        # Supplying the discovered host routes uploads directly to the index.
        with client.index(host=description.host) as index:
            for start in range(0, len(records), BATCH_SIZE):
                documents = []
                for record in records[start:start + BATCH_SIZE]:
                    document = record.copy()
                    document[text_field] = document.pop("text")
                    if "title" in fields and text_field != "title":
                        document["title"] = record["file"]
                    documents.append(document)
                # POST sends the batch to the index host. namespace selects
                # the partition, documents is the JSON body, and timeout is
                # the SDK's request timeout in seconds. Pinecone embeds the text
                # field and returns the number of documents it accepted.
                if trace_api:
                    # Copy one document for display. Shortening the preview
                    # leaves the actual request body unchanged.
                    sample = documents[0].copy()
                    passage = sample[text_field]
                    sample[text_field] = passage[:160] + ("…" if len(passage) > 160 else "")
                    show_api_event("Request · Upsert documents", {
                        "method": "POST",
                        "url": f"https://{description.host}/namespaces/{quote(namespace, safe='')}/documents/upsert",
                        "namespace": namespace,
                        "document_count": len(documents),
                        "body_preview": {"documents": [sample]},
                        "description": "Send this batch for embedding and storage. One document shown.",
                    })
                result = index.documents.upsert(namespace=namespace, documents=documents, timeout=60)
                if trace_api:
                    # The SDK exposes a decoded response object. This count
                    # confirms acceptance. Search visibility can lag behind it.
                    show_api_event("Response · Upsert documents", {
                        "upserted_count": result.upserted_count,
                        "description": "Number of documents Pinecone accepted in this batch.",
                    })
                if result.upserted_count != len(documents):
                    raise RuntimeError(f"Pinecone confirmed {result.upserted_count} of {len(documents)} documents.")
                print(f"Uploaded {start + len(documents)}/{len(records)} passages.", flush=True)


def main():
    # argparse reads the filename arguments and options from the terminal command.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF filenames, usually the four quarterly releases")
    parser.add_argument("--index", help="Existing index name. Defaults to PINECONE_INDEX_NAME.")
    parser.add_argument("--namespace", help="Exact Pinecone namespace to upload to.")
    parser.add_argument("--namespace-prefix", default="alphabet-earnings",
                        help="Prefix for the snapshot namespace printed after extraction.")
    parser.add_argument("--chunk-chars", type=int, default=1000)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true",
                        help="Extract and count passages locally without contacting Pinecone.")
    parser.add_argument("--trace-api", action="store_true",
                        help="Show Pinecone request and response summaries during upload.")
    args = parser.parse_args()
    # Load credentials beside this script. Existing environment variables take precedence.
    load_dotenv(Path(__file__).with_name(".env"))
    if not 0 <= args.overlap_chars < args.chunk_chars:
        parser.error("Require 0 <= overlap < chunk size.")
    # Sort by filename so document numbers are independent of the order of CLI arguments.
    paths = sorted(args.pdfs, key=lambda path: path.name)
    if len({path.name for path in paths}) != len(paths):
        parser.error("Provide PDFs with distinct filenames.")
    index_name = args.index or os.getenv("PINECONE_INDEX_NAME")
    key = os.getenv("PINECONE_API_KEY")
    if not args.dry_run and not (index_name and key):
        parser.error("Set PINECONE_API_KEY and the index name, or use --dry-run.")
    try:
        # Extract every PDF before making requests so an unreadable file fails before any upload.
        records, fingerprint = read_reports(paths, args.chunk_chars, args.overlap_chars)
        namespace = args.namespace or f"{args.namespace_prefix}-{fingerprint}"
        if args.namespace:
            # A shared namespace can contain other reports. Prefix these IDs
            # with the snapshot fingerprint to avoid overwriting their records.
            for record in records:
                record["_id"] = f"{fingerprint}-{record['_id']}"
        print(f"{len(paths)} PDF(s), {len(records)} passages. Namespace: {namespace}", flush=True)
        # The dry run stops after extraction. There is no Pinecone API request on this path.
        if args.dry_run:
            return
        upload(index_name, key, namespace, records, trace_api=args.trace_api)
    except (ValueError, RuntimeError, OSError, PineconeError) as error:
        parser.exit(1, f"Indexing failed: {error}\n")


# START HERE when reading the script. Python calls main() from this guard when
# you run python index_earnings.py. Importing the file only defines its functions.
if __name__ == "__main__":
    main()
