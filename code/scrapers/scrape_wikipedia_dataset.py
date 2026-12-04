# Downloads natural-language text for the NL corpus from a HuggingFace dataset
# (Wikipedia) instead of live-crawling random pages. Streaming avoids pulling
# the whole dataset before sampling, same approach as scrape_code.py.

import argparse
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Missing dependency. Run: pip install datasets huggingface_hub", file=sys.stderr)
    sys.exit(1)


def main():

    # command line options
    parser = argparse.ArgumentParser(
        description="Download Wikipedia articles (via HF datasets streaming) to build the NL corpus.")
    parser.add_argument("--target-gb", type=float, default=1.0,
                        help="Total amount of text to collect in GB")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/natural_language"),
                        help="Folder where the downloaded articles are saved")
    parser.add_argument("--min-length", type=int, default=200,
                        help="Skip articles shorter than this (characters)")
    args = parser.parse_args()

    # relative paths are taken from the src folder
    script_dir = Path(__file__).parent.parent

    output_dir = args.output_dir if args.output_dir.is_absolute() else script_dir / args.output_dir
    # Turn the gb target into bytes
    target_bytes = int(args.target_gb * 1024**3)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Target size     : {target_bytes / 1024**3:.2f} GB ({target_bytes:,} bytes)")

    # stream english wikipedia so nothing big gets downloaded first
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
    )

    # counters for the progress output
    saved_bytes = 0
    file_count = 0
    skipped = 0

    # Keep going until enough text has been saved
    for sample in dataset:

        if saved_bytes >= target_bytes:
            break

        text = sample.get("text", "")
        title = sample.get("title", "")

        # skip stubs
        if not isinstance(text, str) or len(text.strip()) < args.min_length:

            skipped += 1
            continue

        # one article per file, matching the flat *.txt layout clean_text.py expects
        filename = f"wikipedia_{file_count:06d}.txt"
        file_path = output_dir / filename

        # keep the title as a leading line - clean_natural_language() doesn't
        # depend on it, but it's useful context in the raw file
        content = f"{title}\n\n{text}" if title else text
        file_path.write_text(content, encoding="utf-8", errors="replace")

        # count the size in bytes so it matches the target
        saved_bytes += len(content.encode("utf-8"))
        file_count += 1

        # print progress every 500 files
        if file_count % 500 == 0:

            saved_mb = saved_bytes / 1024**2
            target_mb = target_bytes / 1024**2
            print(f"  {file_count} files  {saved_mb:.1f} / {target_mb:.1f} MB")

    # Final summary
    saved_mb = saved_bytes / 1024**2
    print(f"\nDone: {file_count} files, {saved_mb:.1f} MB saved, {skipped} skipped.")


if __name__ == "__main__":
    main()
