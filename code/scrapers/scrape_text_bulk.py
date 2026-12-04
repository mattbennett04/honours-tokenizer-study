# Downloads Wikipedia articles in bulk from the Hugging Face "wikimedia/wikipedia"
# dataset instead of scraping Special:Random one page at a time. Same source data
# as scrape_text.py, but streamed from a prebuilt dump - no per-page HTTP request,
# no rate limiting, so it's orders of magnitude faster for a large target size.

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import unquote

try:
    from datasets import load_dataset
except ImportError:
    print("Missing dependency. Run: pip install datasets huggingface_hub", file=sys.stderr)
    sys.exit(1)

# reuse the live scraper's filename convention so files from either script look the same
sys.path.insert(0, str(Path(__file__).parent))
from scrape_text import url_to_filename


def main():

    # command line options
    parser = argparse.ArgumentParser(description="Bulk-download Wikipedia articles via the HF wikimedia/wikipedia dataset.")
    parser.add_argument("--target-mb", type=float, default=700.0,
                        help="Amount of text to collect, in MB")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/natural_language"),
                        help="Folder where the downloaded articles are saved")
    parser.add_argument("--dataset-config", default="20231101.en",
                        help="wikimedia/wikipedia config name (language + dump date)")
    parser.add_argument("--min-length", type=int, default=500,
                        help="Skip articles shorter than this many characters")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Optional delay between samples, in seconds")
    args = parser.parse_args()

    # Relative paths are taken from the src folder
    script_dir = Path(__file__).parent.parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else script_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # turn the mb target into bytes
    target_bytes = int(args.target_mb * 1024**2)

    print(f"Output directory: {output_dir}")
    print(f"Target size     : {args.target_mb} MB ({target_bytes:,} bytes)")
    print(f"Min length      : {args.min_length} chars\n")

    # Stream articles from the dataset until the byte target is reached
    print(f"Loading wikimedia/wikipedia ({args.dataset_config}), streaming...")
    dataset = load_dataset("wikimedia/wikipedia", args.dataset_config, split="train", streaming=True)

    # counters for the progress output
    saved_bytes = 0
    file_count = 0
    skipped = 0

    for sample in dataset:

        # stop once enough text is saved
        if saved_bytes >= target_bytes:
            break

        text = sample.get("text", "")
        url = sample.get("url", "")

        # skip short articles
        if not isinstance(text, str) or len(text) < args.min_length:

            skipped += 1
            continue

        # the dataset's url field is percent-encoded (e.g. "%20" for spaces) - decode it
        # first so filenames read as underscores between words, not stray "_20"s
        filename = url_to_filename(unquote(url)) if url else f"wikipedia_{file_count:07d}.txt"
        file_path = output_dir / filename

        # Avoid clobbering a file already saved by a previous run (bulk or live)
        if file_path.exists():

            skipped += 1
            continue

        # Save the article text
        file_path.write_text(text, encoding="utf-8", errors="replace")

        saved_bytes += len(text.encode("utf-8"))
        file_count += 1

        # print progress every 500 files
        if file_count % 500 == 0:

            saved_mb = saved_bytes / 1024**2
            target_mb = target_bytes / 1024**2
            print(f"  {file_count:,} files  {saved_mb:.1f} / {target_mb:.1f} MB")

        # optional pause between articles
        if args.delay > 0:
            time.sleep(args.delay)

    # final summary
    saved_mb = saved_bytes / 1024**2
    print()
    print("=" * 50)
    print("Finished downloading Wikipedia articles.")
    print(f"Saved: {file_count:,} files, {saved_mb:.1f} MB")
    print(f"Files saved in: {output_dir}")


if __name__ == "__main__":
    main()
