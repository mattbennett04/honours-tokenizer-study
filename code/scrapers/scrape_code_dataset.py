# Downloads code samples for the code corpus from a HuggingFace dataset
# instead of bigcode/the-stack (which is gated and requires HF auth).
# Uses codeparrot/github-code-clean's auto-generated parquet mirror
# (revision=refs/convert/parquet), which exposes one set of parquet shards
# per <Language>-<license> config - same streaming approach as scrape_code.py.
#
# Only languages with a dedicated "<Language>-all" config in that mirror are
# available (checked via HfApi.list_repo_files): C, C++, C#, Java,
# JavaScript, PHP, Python. TypeScript/Go/Rust/Ruby/Shell aren't offered as
# separate configs there, so they're dropped and the remaining weights
# (from scrape_code.py's original language mix) are kept as-is.

import argparse
import sys
from pathlib import Path

# need the hugging face datasets library
try:
    from datasets import load_dataset
except ImportError:
    print("Missing dependency. Run: pip install datasets huggingface_hub", file=sys.stderr)
    sys.exit(1)

# repo name then extension then HF config then weight
_LANGUAGE_CONFIG = [
    ("python", ".py", "Python-all", 49),
    ("javascript", ".js", "JavaScript-all", 63),
    ("java", ".java", "Java-all", 30),
    ("c-sharp", ".cs", "C#-all", 27),
    ("cpp", ".cpp", "C++-all", 23),
    ("php", ".php", "PHP-all", 18),
    ("c", ".c", "C-all", 17),
]

# turn the weights into fractions of the total
_TOTAL_WEIGHT = sum(weight for *_, weight in _LANGUAGE_CONFIG)

LANGUAGES = [
    {"name": name, "ext": ext, "hf_config": hf_config, "fraction": weight / _TOTAL_WEIGHT}
    for name, ext, hf_config, weight in _LANGUAGE_CONFIG
]


def scrape_language(lang, target_bytes, output_dir):
    """ Download samples for one language until the byte target is reached """

    # Each language gets its own folder
    lang_dir = output_dir / lang["name"]
    lang_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{lang['name']}] target: {target_bytes / 1024**2:.1f} MB")

    # stream the parquet files for this language
    try:
        dataset = load_dataset(
            "codeparrot/github-code-clean",
            data_files=f"{lang['hf_config']}/partial-train/*.parquet",
            revision="refs/convert/parquet",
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

    # Keep pulling samples until weve got enough bytes
    for sample in dataset:

        if saved_bytes >= target_bytes:
            break

        content = sample.get("code", "")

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

        # progress every 500 files
        if file_count % 500 == 0:

            saved_mb = saved_bytes / 1024**2
            target_mb = target_bytes / 1024**2
            print(f"  {file_count} files  {saved_mb:.1f} / {target_mb:.1f} MB")

    saved_mb = saved_bytes / 1024**2
    print(f"  Done: {file_count} files, {saved_mb:.1f} MB saved, {skipped} skipped.")

    return saved_bytes


def main():

    parser = argparse.ArgumentParser(description="Download code samples from codeparrot/github-code-clean (ungated)")
    parser.add_argument("--target-gb", type=float, default=1.0,
                        help="Total amount of code to collect in GB")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/code"),
                        help="Folder where the downloaded code files are saved")
    args = parser.parse_args()

    # paths are relative to the repo root
    script_dir = Path(__file__).parent.parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else script_dir / args.output_dir
    target_bytes = int(args.target_gb * 1024**3)  # convert GB into bytes
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Target size     : {args.target_gb} GB ({target_bytes:,} bytes)")
    print("\nLanguage targets:")
    # show how much each language will get
    for lang in LANGUAGES:

        target_mb = lang["fraction"] * target_bytes / 1024**2
        print(f"  {lang['name']:<12} {lang['fraction']*100:5.1f}%   {target_mb:.0f} MB")

    # each language gets its share of the total
    total_saved = 0
    for lang in LANGUAGES:

        lang_target = int(lang["fraction"] * target_bytes)
        total_saved += scrape_language(lang, lang_target, output_dir)

    total_mb = total_saved / 1024**2
    print()
    print("=" * 50)
    print("Finished downloading code samples.")
    print(f"Total saved: {total_mb:.1f} MB ({total_saved:,} bytes)")
    print(f"Files saved in: {output_dir}")


if __name__ == "__main__":
    main()
