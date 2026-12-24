"""Refresh the managed Audio.cpp size snapshot using Hub file metadata only."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_cpp.catalog import load_catalog
from utils.audio_cpp.releases import stable_version


def file_sizes(key, paths):
    repo, revision = key
    api = HfApi(token=False)
    # Public model metadata can include sizes even when file access is gated.
    info = api.model_info(repo, revision=revision, files_metadata=True)
    return {item.rfilename: item.size for item in info.siblings
            if item.rfilename in paths and item.size is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checked-at", default=date.today().isoformat())
    parser.add_argument("--write", action="store_true", help="Replace the Suite size snapshot.")
    args = parser.parse_args()
    checked_at = date.fromisoformat(args.checked_at).isoformat()
    catalog = load_catalog()
    stable_version(catalog.release_tag)  # Reject the bundled fallback catalog.

    groups = defaultdict(set)
    for package in catalog.iter_packages():
        if package.can_download:
            groups[package.repo, package.revision].update(package.files)

    def lookup(key):
        try:
            return key, file_sizes(key, groups[key])
        except Exception as exc:
            print(f"Size metadata unavailable for {key[0]}@{key[1]}: {exc}", file=sys.stderr)
            return key, {}

    with ThreadPoolExecutor(max_workers=6) as pool:
        by_repo = dict(pool.map(lookup, groups))

    path = ROOT / "utils/audio_cpp/package_size_snapshot.json"
    file_sizes_by_repo = {}
    # Keep immutable downloads still used by older managed runtimes.
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8")).get("file_sizes", {})
        for repo, revisions in previous.items():
            for revision, files in revisions.items():
                if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
                    file_sizes_by_repo.setdefault(repo, {})[revision] = files
    for (repo, revision), files in by_repo.items():
        if not files:
            parser.error(f"No metadata for {repo}@{revision}. Keeping the existing snapshot.")
        file_sizes_by_repo.setdefault(repo, {})[revision] = files
    for package in catalog.iter_packages():
        if package.can_download:
            missing = set(package.files) - by_repo[package.repo, package.revision].keys()
            if missing:
                print(f"Incomplete size metadata: {package.id}: {sorted(missing)}", file=sys.stderr)
    if not by_repo:
        parser.error("No downloadable packages.")

    snapshot = {"release": catalog.release_tag, "checked_at": checked_at, "file_sizes": file_sizes_by_repo}
    output = json.dumps(snapshot, indent=2, sort_keys=True)
    if args.write:
        path.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
