# Downloads random Wikipedia articles to build the NL corpus.

import argparse
import hashlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    print("Missing dependencies. Run: pip install requests beautifulsoup4", file=sys.stderr)
    sys.exit(1)

# this page redirects to a random article every time
RANDOM_URL = "https://en.wikipedia.org/wiki/Special:Random"

# Pretend to be a normal browser
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def url_to_filename(url):
    """ Turn an article URL into a safe filename """

    parsed_url = urlparse(url)

    # use the url path as the name
    slug = parsed_url.path.strip("/").replace("/", "_")

    if slug:
        filename = f"{parsed_url.netloc}__{slug}"
    else:
        filename = parsed_url.netloc

    # Replace anything that isn't a word character, hyphen, or dot
    filename = re.sub(r"[^\w\-.]", "_", filename)
    # squash repeated underscores
    filename = re.sub(r"_+", "_", filename).strip("_")

    # Long article titles get truncated and a short hash appended to keep names unique
    if len(filename) > 80:

        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        filename = f"{filename[:72]}_{url_hash}"

    return filename + ".txt"


def fetch_random_article(timeout=10, max_retries=5):
    """ Fetch one random Wikipedia article and return its URL and text """

    # A 429 means we're being rate-limited, not that anything is actually wrong -
    # back off and retry instead of throwing the attempt away, otherwise running many
    # worker threads just burns most of its attempts on requests that would have
    # worked a second later
    backoff = 1.0
    # try a few times before giving up
    for attempt in range(max_retries):

        try:
            response = requests.get(RANDOM_URL, headers=HEADERS, timeout=timeout, allow_redirects=True)

            # rate limited so wait and try again
            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After")
                # use the wait time wikipedia asks for if it gives one
                wait = float(retry_after) if retry_after else backoff
                time.sleep(wait)
                backoff *= 2
                continue

            # any other bad status counts as an error
            response.raise_for_status()
            break

        except requests.RequestException as error:

            # Give up on the last try
            if attempt == max_retries - 1:

                print(f"  failed to fetch page: {error}", file=sys.stderr)
                return None, None

            time.sleep(backoff)
            backoff *= 2

    # only runs if the loop never hit break
    else:

        print("  failed to fetch page: exceeded retries after repeated 429s", file=sys.stderr)
        return None, None

    content_type = response.headers.get("Content-Type", "")

    if "text/html" not in content_type:

        print(f"  skipped non-HTML page: {content_type}", file=sys.stderr)
        return None, None

    # Pull out the main text from the Wikipedia page
    soup = BeautifulSoup(response.text, "html.parser")
    content = soup.find("div", id="mw-content-text")

    if content is None:
        return response.url, ""

    text_parts = []
    # keep paragraphs and headings only
    for tag in content.find_all(["p", "h2", "h3"]):

        text = tag.get_text(separator=" ").strip()
        if text:
            text_parts.append(text)

    return response.url, "\n\n".join(text_parts)


def worker_attempt(output_dir, min_length, seen_urls, lock):
    """ Single fetch and save attempt run by one worker thread """

    # gives the saved filename and char count on success, or None if this attempt was skipped
    url, text = fetch_random_article()

    # fetch failed or wasnt html
    if url is None or text is None:
        return None

    # only the seen_urls check+add needs the lock - it's the one piece of state
    # actually shared between threads. Keeping the file write outside it means
    # worker threads no longer serialise on disk I/O, which was defeating the
    # point of running them concurrently in the first place.
    with lock:

        # Skip articles we already have
        if url in seen_urls:

            print(f"  skipped duplicate: {url}")
            return None

        seen_urls.add(url)

    # too short to be useful
    if len(text) < min_length:

        print(f"  skipped short article: {len(text)} chars")
        return None

    filename = url_to_filename(url)
    file_path = output_dir / filename

    # Avoid overwriting an existing file with the same slug
    if file_path.exists():

        url_hash = hashlib.md5(url.encode()).hexdigest()[:6]
        file_path = output_dir / f"{file_path.stem}_{url_hash}.txt"

    # save the article text
    file_path.write_text(text, encoding="utf-8")

    return file_path.name, len(text)


def main():

    parser = argparse.ArgumentParser(description="Download random Wikipedia articles as text files")
    parser.add_argument("--count", type=int, default=100,
                        help="Number of articles to save")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/natural_language"),
                        help="Folder where the text files should be saved")
    parser.add_argument("--min-length", type=int, default=500,
                        help="Skip articles shorter than this many characters")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Seconds to wait between requests")
    # Number of parallel fetch loops, each still waits --delay between its own
    # requests so raising this scales the overall request rate roughly linearly
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of parallel worker threads fetching articles")
    args = parser.parse_args()

    # repo root
    script_dir = Path(__file__).parent.parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else script_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    count = args.count
    delay = args.delay

    # Keep fetching random articles until enough have been saved
    seen_urls = set()
    lock = threading.Lock()
    saved = 0
    skipped = 0
    attempts = 0

    print(f"Output directory: {output_dir}")
    print(f"Articles needed : {count}")
    print(f"Minimum length  : {args.min_length} chars")
    print(f"Delay           : {delay}s")
    print(f"Concurrency     : {args.concurrency}\n")

    # Concurrency>1 runs several fetch loops in parallel threads instead of one
    # request at a time - each thread still waits `delay` between its own requests,
    # so total request rate scales with concurrency without hammering Wikipedia
    # from a single thread with no gap at all
    if args.concurrency <= 1:

        # single thread version
        while saved < count:

            attempts += 1
            result = worker_attempt(output_dir, args.min_length, seen_urls, lock)
            if result:

                name, chars = result
                saved += 1
                print(f"[{saved}/{count}] saved {name} ({chars:,} chars)")

            else:
                skipped += 1

            # Wait between requests
            if saved < count:
                time.sleep(delay)

    else:

        # lock for the counters shared by the threads
        progress_lock = threading.Lock()
        in_flight = 0

        # A thread reserves a slot (saved + in_flight) before it starts fetching, not after
        # it finishes. Without this several threads can all see saved < count at once near the
        # end of the run and all commit, overshooting the requested count
        def worker_loop():

            nonlocal saved, skipped, attempts, in_flight
            while True:

                with progress_lock:

                    if saved + in_flight >= count:
                        return

                    in_flight += 1
                    attempts += 1

                # fetch outside the lock so threads can run at once
                result = worker_attempt(output_dir, args.min_length, seen_urls, lock)

                with progress_lock:

                    in_flight -= 1
                    if result:

                        name, chars = result
                        saved += 1
                        print(f"[{saved}/{count}] saved {name} ({chars:,} chars)")

                    else:
                        skipped += 1

                time.sleep(delay)

        # start the threads and wait for them all to finish
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:

            futures = [pool.submit(worker_loop) for _ in range(args.concurrency)]
            for f in futures:
                f.result()

    print()
    print(f"Done. Saved {saved} articles, skipped {skipped}, attempts: {attempts}.")
    print(f"Files saved to: {output_dir}")


if __name__ == "__main__":
    main()
