"""Export only reviewed source files, without local file metadata."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from version import NAME

ROOT = Path(__file__).resolve().parent
FILES = (
    ".gitattributes",
    ".gitignore",
    "LICENSE",
    "README.md",
    "docs/desktop.png",
    "build.cmd",
    "build.sh",
    "falcon.py",
    "miner.py",
    "desktop.py",
    "cuda.py",
    "source_release.py",
    "version.py",
    "package_release.py",
    "gpu.cu",
    "probe.cu",
    "sha3.cuh",
    "bc3.cuh",
    "mix.cuh",
    "constants.cuh",
    "test_miner.py",
    "test_desktop.py",
    "static/LICENSE",
    "static/bc3.png",
    "static/fjar.png",
    "static/codefalcon.png",
    "static/falcon-night.webp",
)


def export():
    package = ROOT / "dist" / f"{NAME}-source.zip"
    package.parent.mkdir(exist_ok=True)
    with ZipFile(package, "w") as archive:
        for name in FILES:
            path = ROOT / name
            if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
                raise ValueError(f"Unexpected source path: {name}")
            info = ZipInfo(NAME + "/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name == "build.sh" else 0o100644) << 16
            data = path.read_bytes()
            if path.suffix not in (".png", ".webp"):
                data = data.replace(b"\r\n", b"\n")
                if path.suffix == ".cmd":
                    data = data.replace(b"\n", b"\r\n")
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(package.name)


if __name__ == "__main__":
    export()
