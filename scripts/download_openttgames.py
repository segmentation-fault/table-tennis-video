"""Download OpenTTGames (Voeikov et al., CVPRW 2020) videos + markup.

File list taken from the community TTNet repo's download script.
Usage: python scripts/download_openttgames.py [--split test|train|all] [--only test_1 ...]
"""
import argparse
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://lab.osai.ai/datasets/openttgames/data/"
SPLITS = {"test": [f"test_{i}" for i in range(1, 8)], "train": [f"game_{i}" for i in range(1, 6)]}
ROOT = Path(__file__).resolve().parents[1] / "data" / "openttgames"


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--markup-only", action="store_true")
    a = ap.parse_args()
    names = SPLITS["test"] + SPLITS["train"] if a.split == "all" else SPLITS[a.split]
    if a.only:
        names = [n for n in names if n in a.only]
    for n in names:
        d = ROOT / n
        d.mkdir(parents=True, exist_ok=True)
        z = d / f"{n}.zip"
        fetch(BASE + f"{n}.zip", z)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():  # guard against path traversal
                if Path(m).is_absolute() or ".." in Path(m).parts:
                    raise RuntimeError(f"unsafe path in zip: {m}")
            zf.extractall(d)
        if not a.markup_only:
            fetch(BASE + f"{n}.mp4", d / f"{n}.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
