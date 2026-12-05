"""Download the Chronos-T5 (small) model weights.

Primary source: the Hugging Face Hub.  Fallback (used when the Hub is
unreachable): the ModelScope mirror ``AI-ModelScope/chronos-t5-small``.

Usage:
    python scripts/download_chronos.py [--dest models/chronos-t5-small]

After downloading, point the pipeline at the local weights:

    export CHRONOS_MODEL_DIR=<repo>/models/chronos-t5-small
    python scripts/run_foundation.py --model-path <repo>/models/chronos-t5-small
"""
import argparse
import sys
from pathlib import Path
from urllib.request import Request, urlopen

FILES = ["config.json", "generation_config.json", "model.safetensors"]
HF_BASE = "https://huggingface.co/amazon/chronos-t5-small/resolve/main"
MS_BASE = "https://modelscope.cn/models/AI-ModelScope/chronos-t5-small/resolve/master"
CHUNK = 1024 * 1024


def fetch(url: str, dest: Path) -> bool:
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="")
        print()
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"\nfailed ({exc})")
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dest", default=str(Path(__file__).resolve().parents[1] / "models" / "chronos-t5-small")
    )
    args = parser.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    for fname in FILES:
        target = dest / fname
        if target.exists() and target.stat().st_size > 0:
            print(f"{fname}: already present")
            continue
        print(f"downloading {fname} ...")
        if not fetch(f"{HF_BASE}/{fname}", target):
            print("Hugging Face failed; trying the ModelScope mirror ...")
            if not fetch(f"{MS_BASE}/{fname}", target):
                sys.exit(f"could not download {fname}")
    print(f"\nChronos weights ready in {dest}")
    print(f"Set CHRONOS_MODEL_DIR={dest} or pass --model-path {dest}")


if __name__ == "__main__":
    main()
