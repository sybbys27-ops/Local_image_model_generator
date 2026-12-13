"""One-time local import of prompt.txt into Prompt-5 and Prompt-6."""
import argparse
import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
GROUPS = [f"Prompt-{i}" for i in range(1, 9)]
CAPACITY = 50
EXPECTED = {"Prompt-5": 40, "Prompt-6": 50}


def parse_source(path):
    result = {}
    group = None
    pending = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        header = re.match(r"^\(\d+\)\s*prompt-([56])(?!\d)", line, re.I)
        if header:
            if pending is not None:
                raise ValueError("Missing prompt text before section header.")
            group = f"Prompt-{header.group(1)}"
            if group in result:
                raise ValueError(f"Duplicate section: {group}")
            result[group] = []
            continue
        if group is None:
            raise ValueError("Unexpected text before section header.")
        title = re.match(r"^(\d+)\.\s+(.+)$", line)
        if title:
            if pending is not None:
                raise ValueError(f"Missing text in {group}.")
            number = int(title.group(1))
            if number != len(result[group]) + 1:
                raise ValueError(f"Unexpected number in {group}: {number}")
            pending = title.group(2)
        else:
            if pending is None:
                raise ValueError(f"Unexpected prompt line in {group}: {line}")
            result[group].append({"title": pending, "prompt": line})
            pending = None
    if pending is not None or {g: len(v) for g, v in result.items()} != EXPECTED:
        raise ValueError("Expected exactly 40 entries in Prompt-5 and 50 in Prompt-6.")
    return result


def read_library(path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or set(raw) not in tuple(set(GROUPS[:n]) for n in (4, 6, 8)):
        raise ValueError("Unexpected JSON group structure; no changes made.")
    data = {}
    for group in GROUPS:
        slots = raw.get(group, [])
        if not isinstance(slots, list) or len(slots) > CAPACITY:
            raise ValueError(f"Invalid slots in {group}")
        for item in slots:
            if item is not None and (
                not isinstance(item, dict)
                or not isinstance(item.get("title"), str)
                or not isinstance(item.get("prompt"), str)
            ):
                raise ValueError(f"Invalid entry in {group}")
        data[group] = slots + [None] * (CAPACITY - len(slots))
    return raw, data


def atomic_write(path, data):
    fd, temp = tempfile.mkstemp(prefix=".prompt_import-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace conflicting occupied slots in Prompt-5/6.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check and report without changing any file.")
    args = parser.parse_args()

    source = BASE / "prompt.txt"
    target = BASE / "prompt_presets.json"
    incoming = parse_source(source)
    original_bytes = target.read_bytes()
    raw, data = read_library(target)
    conflicts = []
    counts = {"new": 0, "same": 0, "overwrite": 0}
    for group, entries in incoming.items():
        for i, entry in enumerate(entries):
            old = data[group][i]
            if old == entry:
                counts["same"] += 1
                continue
            if old is not None:
                conflicts.append(f"{group} / {i + 1:02d}")
                counts["overwrite"] += 1
            else:
                counts["new"] += 1
            data[group][i] = entry
    print(f"New: {counts['new']}, unchanged: {counts['same']}, conflicts: {counts['overwrite']}")
    if conflicts:
        print("Occupied slots: " + ", ".join(conflicts))
    if args.dry_run:
        print("Dry run: no files changed.")
        return
    if conflicts and not args.overwrite:
        print("Import stopped. Existing data unchanged. Use --overwrite only to replace listed slots.")
        return
    if raw == data:
        print("Already imported. No changes needed.")
        return
    if target.read_bytes() != original_bytes:
        raise ValueError("JSON changed during import. Close the app and retry.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = BASE / f"prompt_presets.backup_{stamp}.json"
    shutil.copy2(target, backup)
    atomic_write(target, data)
    # Read back the file and verify all groups, not just the imported groups.
    if json.loads(target.read_text(encoding="utf-8")) != data:
        raise RuntimeError(f"Verification failed. Backup: {backup}")
    print(f"Import complete: {sum(EXPECTED.values())} source entries.")
    print(f"Backup: {backup.name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Import failed: {exc}")
