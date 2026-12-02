"""Package only the inference checkpoints and run metrics needed by Render."""
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHS = ("convnext_tiny", "densenet121", "resnet50", "efficientnet_b0")


def main(output: str | None = None):
    destination = Path(output) if output else PROJECT_ROOT / "external" / "cxr_model_artifacts.zip"
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    for arch in ARCHS:
        for seed in range(3):
            run = PROJECT_ROOT / "runs" / f"{arch}_raw_s{seed}"
            names = ("best.pt", "metrics.json") if seed == 0 else ("metrics.json",)
            inputs.extend((run / name, Path("runs") / run.name / name) for name in names)
    missing = [str(source) for source, _ in inputs if not source.is_file()]
    if missing:
        raise FileNotFoundError("Required artifacts are missing:\n" + "\n".join(missing))

    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            for source, archive_name in inputs:
                archive.write(source, archive_name.as_posix())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Created {destination} ({destination.stat().st_size / (1024**2):.1f} MiB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
