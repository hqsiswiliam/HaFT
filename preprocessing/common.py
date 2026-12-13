import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        if path.suffix == ".json":
            return json.load(handle)
        return [json.loads(line) for line in handle if line.strip()]


def canonical_bytes(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows)


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def manifest():
    return json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))["datasets"]


def verify_records(entry, rows):
    actual_hash = sha256(canonical_bytes(rows))
    expected_hash = entry["canonical_records_sha256"]
    if len(rows) != entry["records"] or actual_hash != expected_hash:
        raise ValueError(
            f'{entry["materialize_as"]}: expected {entry["records"]} records '
            f'with SHA-256 {expected_hash}, got {len(rows)} with SHA-256 {actual_hash}'
        )
    return rows


def verify(entry, root=ROOT):
    path = root / entry["path"]
    if sha256(path.read_bytes()) != entry["sha256"]:
        raise ValueError(f"File checksum mismatch: {path}")
    return verify_records(entry, read_rows(path))
