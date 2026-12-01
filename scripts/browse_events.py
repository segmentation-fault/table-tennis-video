"""List rallies in OpenTTGames markup to pick demo clips."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.io import DATA, FPS, load, split_rallies  # noqa: E402

for d in sorted(DATA.glob("*")):
    m = load(d.name)
    for i, r in enumerate(split_rallies(m)):
        seq = " ".join("B" if e == "bounce" else "N" for _, e in r.events)
        print(f"{m.name:7s} #{i:02d} {r.start:6d}-{r.end:6d} {(r.end-r.start)/FPS:5.1f}s  B={r.n_bounce:2d} N={r.n_net:2d}  {seq}")
