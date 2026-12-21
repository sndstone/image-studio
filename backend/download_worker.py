"""Cancellable Hugging Face downloads with bounded retries for transient network failures."""
import fnmatch
import json
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError


def download(source):
    for attempt in range(4):
        try:
            snapshot = Path(snapshot_download(repo_id=source["repo"], allow_patterns=source["patterns"],
                                              revision=source.get("revision")))
            files = [p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()]
            patterns = source["patterns"]
            if not any(fnmatch.fnmatch(f, p) for f in files for p in patterns):
                raise RuntimeError(f"No files matched the requested download in {source['repo']}: {patterns}")
            # Wildcards can describe optional files, but explicitly named files are required.
            missing = [p for p in patterns if not any(c in p for c in "*?[") and p not in files]
            if missing:
                raise RuntimeError(f"Missing required files in {source['repo']}: {missing}")
            return
        except (httpx.TransportError, HfHubHTTPError, ConnectionError, TimeoutError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if isinstance(error, GatedRepoError) or status in (401, 403) or (status and status < 500 and status not in (408, 429)):
                raise
            if attempt == 3:
                raise
            delay = 2 ** attempt
            print(f"Network error; retrying in {delay}s: {error}", flush=True)
            time.sleep(delay)


def main():
    for source in json.loads(sys.argv[1]):
        print(f"Downloading {source['repo']} {source['patterns']}", flush=True)
        download(source)
    print("done", flush=True)


if __name__ == "__main__":
    main()
