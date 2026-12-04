# Downloads code samples from The Stack and saves them locally.

import argparse
import sys
import time
from pathlib import Path

# need the hugging face datasets library
try:
    from datasets import load_dataset
except ImportError:
    print("Missing dependency. Run: pip install datasets huggingface_hub", file=sys.stderr)
    sys.exit(1)

# Weights are based on rough GitHub language popularity  - they control what fraction of the total target size each language gets
_LANGUAGE_CONFIG = [
    ("python", ".py", 49),
    ("javascript", ".js", 63),
    ("typescript", ".ts", 38),
    ("java", ".java", 30),
    ("c-sharp", ".cs", 27),
    ("cpp", ".cpp", 23),
    ("php", ".php", 18),
    ("c", ".c", 17),
    ("go", ".go", 14),
    ("rust", ".rs", 13),
    ("ruby", ".rb", 8),
    ("shell", ".sh", 6),
]

# Turn the weights into fractions of the total
_TOTAL_WEIGHT = sum(weight for _, _, weight in _LANGUAGE_CONFIG)

LANGUAGES = [
    {"name": name, "ext": ext, "fraction": weight / _TOTAL_WEIGHT}
    for name, ext, weight in _LANGUAGE_CONFIG
]


def scrape_language(lang, target_bytes, output_dir, delay):
    """ Download samples for one language until the byte target is reached """

    # each language gets its own folder
    lang_dir = output_dir / lang["name"]
    lang_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{lang['name']}] target: {target_bytes / 1024**2:.1f} MB")

    try:
        # Streaming avoids downloading the whole dataset before sampling
        dataset = load_dataset(
            "bigcode/the-stack",
            data_dir=f"data/{lang['name']}",
            split="train",
            streaming=True,
        )
    except Exception as error:

        print(f"  Could not load {lang['name']}: {error}", file=sys.stderr)
        return 0

    # counters for this language
    saved_bytes = 0
    file_count = 0
    skipped = 0

    # keep pulling samples until weve got enough bytes
    for sample in dataset:

        if saved_bytes >= target_bytes:
            break

        content = sample.get("content", "")

        # too short to be worth keeping
        if not isinstance(content, str) or len(content.strip()) < 50:

            skipped += 1
            continue

        # name files by language and a running number
        filename = f"{lang['name']}_{file_count:06d}{lang['ext']}"
        file_path = lang_dir / filename

        file_path.write_text(content, encoding="utf-8", errors="replace")

        saved_bytes += len(content.encode("utf-8"))  # count the size in bytes
        file_count += 1

        # print progress every 500 files
        if file_count % 500 == 0:

            saved_mb = saved_bytes / 1024**2
            target_mb = target_bytes / 1024**2
            print(f"  {file_count} files  {saved_mb:.1f} / {target_mb:.1f} MB")

        # optional pause between samples
        if delay > 0:
            time.sleep(delay)

    saved_mb = saved_bytes / 1024**2

    print(f"  Done: {file_count} files, {saved_mb:.1f} MB saved, {skipped} skipped.")

    return saved_bytes


def main():

    parser = argparse.ArgumentParser(description="Download code samples from The Stack")
    parser.add_argument("--target-gb", type=float, default=1.5,
                        help="Total amount of code to collect in GB")
    parser.add_argument("--output-dir", type=Path, default=Path("code/raw"),
                        help="Folder where the downloaded code files are saved")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Delay between samples, in seconds")
    args = parser.parse_args()

    # paths are relative to the repo root
    script_dir = Path(__file__).parent.parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else script_dir / args.output_dir

    # convert GB into bytes
    target_bytes = int(args.target_gb * 1024**3)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Target size     : {args.target_gb} GB ({target_bytes:,} bytes)")

    print("\nLanguage targets:")

    # Show how much each language will get
    for lang in LANGUAGES:

        target_mb = lang["fraction"] * target_bytes / 1024**2
        percentage = lang["fraction"] * 100
        print(f"  {lang['name']:<14} {percentage:5.1f}%   {target_mb:.0f} MB")

    total_saved = 0

    # download each language in turn
    for lang in LANGUAGES:

        lang_target = int(lang["fraction"] * target_bytes)
        total_saved += scrape_language(lang, lang_target, output_dir, args.delay)

    total_mb = total_saved / 1024**2

    print()
    print("=" * 50)
    print("Finished downloading code samples.")
    print(f"Total saved: {total_mb:.1f} MB ({total_saved:,} bytes)")
    print(f"Files saved in: {output_dir}")


if __name__ == "__main__":
    main()
