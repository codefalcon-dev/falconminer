"""Build versioned packages; do not include local caches or filesystem metadata."""

import argparse
import gzip
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from version import NAME, VERSION

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ASSETS = ("static/LICENSE", "static/codefalcon.png", "static/falcon-night.webp", "static/bc3.png", "static/fjar.png")


def windows():
    numbers = (*map(int, VERSION.split(".")), 0)
    metadata = {
        "CompanyName": "CodeFalcon",
        "FileDescription": "FalconMiner NVIDIA CUDA",
        "FileVersion": VERSION,
        "InternalName": NAME,
        "OriginalFilename": NAME + ".exe",
        "ProductName": "FalconMiner",
        "ProductVersion": VERSION,
    }
    entries = ",\n".join(f"StringStruct({key!r},{value!r})" for key, value in metadata.items())
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        resource = work / "version.txt"
        resource.write_text(
            f"""VSVersionInfo(
 ffi=FixedFileInfo(filevers={numbers},prodvers={numbers},mask=63,flags=0,OS=262148,fileType=1,subtype=0,date=(0,0)),
 kids=[StringFileInfo([StringTable('040904B0',[{entries}])]),
 VarFileInfo([VarStruct('Translation',[1033,1200])])])""",
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--windowed",
            "--exclude-module",
            "numpy",
            "--onefile",
            "--icon",
            str(ROOT / ASSETS[1]),
            "--name",
            NAME,
            "--version-file",
            str(resource),
            "--distpath",
            str(DIST),
            "--specpath",
            tmp,
            "--workpath",
            str(work / "work"),
            "--add-binary",
            str(ROOT / "falcon.dll") + ";.",
            "--add-data",
            str(ROOT / "LICENSE") + ";.",
        ]
        for asset in ASSETS:
            cmd.extend(["--add-data", str(ROOT / asset) + ";static"])
        subprocess.run(
            [*cmd, str(ROOT / "falcon.py")], check=True, env={**os.environ, "SOURCE_DATE_EPOCH": "0"}
        )


def linux():
    package = DIST / (NAME + "-linux-x86_64.tar.gz")
    with (
        package.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        tarfile.open(mode="w", fileobj=gz) as tar,
    ):
        for name in (
            "falcon.py",
            "version.py",
            "desktop.py",
            "miner.py",
            "cuda.py",
            "libfalcon.so",
            "LICENSE",
            "README.md",
            "docs/desktop.png",
            *ASSETS,
        ):
            launcher = name == "falcon.py"
            path = ROOT / name
            data = path.read_bytes()
            if path.suffix in (".py", ".md"):
                data = data.replace(b"\r\n", b"\n")
            if launcher:
                data = b"#!/usr/bin/env python3\n" + data
            info = tarfile.TarInfo(NAME + "/" + (NAME if launcher else name))
            info.size = len(data)
            info.mode = 0o755 if launcher else 0o644
            tar.addfile(info, io.BytesIO(data))
    print(package.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform", choices=["windows", "linux"])
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    if args.platform == "windows":
        windows()
    else:
        linux()
