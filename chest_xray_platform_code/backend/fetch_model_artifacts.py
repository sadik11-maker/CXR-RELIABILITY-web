"""Fetch seed-0 checkpoints from a private artifact archive when deploying."""
import os
from pathlib import Path, PurePosixPath
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from config import PROJECT_ROOT

RUNS = Path(os.getenv("CXR_RUNS_DIR", PROJECT_ROOT / "runs")).resolve()
ARCHS = ("convnext_tiny", "densenet121", "resnet50", "efficientnet_b0")
EXPECTED = {
    f"{arch}_raw_s{seed}/{filename}"
    for arch in ARCHS
    for seed in range(3)
    for filename in (("best.pt", "metrics.json") if seed == 0 else ("metrics.json",))
}


def main():
    if all((RUNS / f"{arch}_raw_s0" / "best.pt").is_file() for arch in ARCHS):
        print("All seed-0 checkpoints already exist.")
        return
    url = os.getenv("CXR_MODEL_ARCHIVE_URL", "").strip()
    if not url:
        print("CXR_MODEL_ARCHIVE_URL is unset; API will start with inference disabled.")
        return

    RUNS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=RUNS.parent, suffix=".zip", delete=False) as temp:
        archive = Path(temp.name)
    try:
        with urlopen(url, timeout=180) as response, archive.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        with ZipFile(archive) as zipped:
            members = {}
            for item in zipped.infolist():
                parts = PurePosixPath(item.filename).parts
                if parts and parts[0] == "runs":
                    parts = parts[1:]
                name = PurePosixPath(*parts).as_posix()
                if name in EXPECTED and not item.is_dir():
                    members[name] = item
            missing = EXPECTED - members.keys()
            if missing:
                raise RuntimeError(f"Model archive is missing: {', '.join(sorted(missing))}")
            for name, item in members.items():
                target = (RUNS / name).resolve()
                if RUNS not in target.parents:
                    raise RuntimeError("Unsafe path in model archive.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(item) as source, target.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
        print("Downloaded the seed-0 checkpoints and saved run metrics.")
    finally:
        archive.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
