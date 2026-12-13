"""Install the official Mamba-2 Python/Triton path and einops in a dedicated import directory.

Run with the same Python as the project. The Qwen runtime is never upgraded.
Supply --offline with a --wheels directory if the files are already available.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

MAMBA = "mamba_ssm-2.3.2.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
EINOPS = "einops-0.8.1-py3-none-any.whl"
SHA256 = {
    MAMBA: "af35ab0ff67e345c9a21d1a15da02048abf4bf3041f2a8cbe11611d7ede34470",
    EINOPS: "919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737",
}


def urls(file):
    if file == MAMBA:
        yield "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/" + MAMBA.replace(
            "+", "%2B"
        )
        yield "https://api.github.com/repos/state-spaces/mamba/releases/assets/415994799"
    else:
        with urlopen("https://pypi.org/pypi/einops/0.8.1/json", timeout=45) as source:
            for row in json.load(source)["urls"]:
                if row["filename"] == EINOPS and row["url"].startswith("https://files.pythonhosted.org/"):
                    yield row["url"]


def validate(path, name):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def wheel(folder, name, offline):
    dst = folder / name
    if offline or dst.exists():
        validate(dst, name)
        return dst
    folder.mkdir(exist_ok=True, parents=True)
    problems = []
    for url in urls(name):
        req = Request(url, headers={"Accept": "application/octet-stream", "User-Agent": "MambaLoop-ViT"})
        try:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / name
                with urlopen(req, timeout=120) as resp, staged.open("xb") as stream:
                    shutil.copyfileobj(resp, stream)
                validate(staged, name)
                staged.replace(dst)
                return dst
        except (OSError, ValueError) as error:
            problems.append(str(error))
    raise RuntimeError(f"Could not obtain pinned {name} from its release: {problems}")


def mamba2_modules(path, target):
    """Load only Mamba-2. The unrelated Mamba-1 extension in this wheel has a C++ ABI conflict.

    Copy each selected module verbatim. The local package initializer exposes only Mamba2.
    Keep distribution metadata and license without claiming that omitted binaries are present.
    """
    validate(path, MAMBA)
    base = Path("mamba_ssm")
    meta = Path("mamba_ssm-2.3.2.post1.dist-info")
    modules = {
        base / s
        for s in (
            "modules/mamba2.py",
            "modules/__init__.py",
            "utils/torch.py",
            "utils/determinism.py",
            "utils/__init__.py",
            "ops/__init__.py",
            "distributed/distributed_utils.py",
            "distributed/tensor_parallel.py",
            "distributed/__init__.py",
        )
    }
    with zipfile.ZipFile(path) as package:
        for key in package.namelist():
            relative = Path(key)
            if (
                relative in modules
                or (relative.parent == base / "ops/triton" and relative.suffix == ".py")
                or (relative.parent == meta and relative.name in {"LICENSE", "AUTHORS", "METADATA"})
            ):
                dest = target / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(package.read(key))
    for required in (base / "modules/mamba2.py", base / "ops/triton/ssd_combined.py", meta / "LICENSE"):
        if not (target / required).is_file():
            raise ValueError(f"Missing official code or license {required}")
    (target / base / "__init__.py").write_text(
        "# MambaLoop-ViT modification. Load just the official Mamba2 path.\n"
        '__version__ = "2.3.2.post1"\nfrom mamba_ssm.modules.mamba2 import Mamba2\n'
    )


def install(args):
    import torch
    import triton

    if (
        sys.version_info[:2] != (3, 12)
        or sys.implementation.name != "cpython"
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or torch.__version__ != "2.6.0+cu124"
        or torch.compiled_with_cxx11_abi()
        or triton.__version__ != "3.2.0"
    ):
        raise RuntimeError("Expected CPython 3.12 Linux x86-64, torch 2.6.0+cu124 (old ABI), Triton 3.2.0")
    if args.target.exists():
        raise FileExistsError("Choose a fresh target directory")
    paths = {k: wheel(args.wheels, k, args.offline) for k in SHA256}
    args.target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.target.parent) as tmp:
        install_to = Path(tmp) / "packages"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-cache-dir",
                "--no-deps",
                "--no-compile",
                "--target",
                str(install_to),
                str(paths[EINOPS]),
            ],
            check=True,
        )
        mamba2_modules(paths[MAMBA], install_to)
        install_to.rename(args.target)
    print("Optional modules installed in", args.target)
    print("Add this directory to PYTHONPATH for the candidate-gate experiment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path("artifacts/bimamba/packages"))
    parser.add_argument("--wheels", type=Path, default=Path("artifacts/bimamba/wheels"))
    parser.add_argument("--offline", action="store_true")
    install(parser.parse_args())
