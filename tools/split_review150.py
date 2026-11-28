"""Split the independent reviewer's 150 adversarial instructions into a dev half and a held-out half.

The split is a fixed function of the instruction text: md5(text) first byte even -> dev, odd -> held-out.
Run once; the outputs (tests/paraphrases_review150_dev.txt / _heldout.txt) are committed.
    python tools/split_review150.py /tmp/rv/c150.txt
"""
import hashlib
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "tests"
dev, held = [], []
for line in src.read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    text = line.split("|", 4)[4].strip()
    (dev if hashlib.md5(text.encode()).digest()[0] % 2 == 0 else held).append(line)
hdr = "# From the independent reviewer's 150 adversarial instructions (source /tmp/rv/c150.txt). Split: md5(text)[0] even -> dev, odd -> held-out.\n"
(out / "paraphrases_review150_dev.txt").write_text(hdr + "\n".join(dev) + "\n")
(out / "paraphrases_review150_heldout.txt").write_text(
    hdr + "# HELD OUT: do not read failures while fixing; report once at the end.\n" + "\n".join(held) + "\n")
print(len(dev), len(held))
