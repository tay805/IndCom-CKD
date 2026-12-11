import sys
import time
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
TABLES = ["DEMO", "BIOPRO", "CBC", "GHB", "HDL", "TCHOL", "BMX", "DIQ", "BPQ", "MCQ", "SMQ", "ALB_CR"]
FILES = []
for suffix, year, bp in [("G", 2011, "BPX"), ("H", 2013, "BPX"), ("I", 2015, "BPX"), ("L", 2021, "BPXO")]:
    FILES += [(f"{t}_{suffix}", year) for t in TABLES + [bp]]
FILES += [(f"P_{t}", 2017) for t in TABLES + ["BPXO"]]
for name, year in FILES:
    dst = OUT / f"{name}.xpt"
    if dst.exists() and dst.stat().st_size > 0 and dst.read_bytes()[:20].startswith(b"HEADER RECORD"):
        continue
    tmp = dst.with_suffix(".part")
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(BASE.format(year=year, name=name), tmp)
            if not tmp.read_bytes()[:20].startswith(b"HEADER RECORD"):
                raise ValueError(f"not an XPT file: {name}")
            tmp.replace(dst)
            break
        except Exception as e:
            print("retry", name, attempt + 1, e)
            time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit(f"download failed: {name}")
print("raw files:", len(list(OUT.glob("*.xpt"))))
