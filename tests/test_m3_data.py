"""M3 data files match data/train/MANIFEST.json (sha256, size, lines, split counts). No model download."""
import hashlib
import json

from tlqr import paths

MANIFEST = paths.DATA / "train" / "MANIFEST.json"


def test_manifest_checksums():
    for f in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]:
        b = (paths.ROOT / f["path"]).read_bytes()
        assert hashlib.sha256(b).hexdigest() == f["sha256"], f["path"]
        assert len(b) == f["bytes"], f["path"]


def test_pairs_splits():
    for f in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]:
        if "split" not in f:
            continue
        rows = [json.loads(line) for line in (paths.ROOT / f["path"]).read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == f["lines"]
        assert {s: sum(r["split"] == s for r in rows) for s in ("train", "val")} == f["split"]
        # the split is by chunk: no chunk has pairs in both
        by_chunk = {}
        for r in rows:
            by_chunk.setdefault(r["chunk_id"], set()).add(r["split"])
        assert all(len(s) == 1 for s in by_chunk.values())
