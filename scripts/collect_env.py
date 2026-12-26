"""Collect runtime environment and package versions for reproducibility."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys


def main() -> None:
    info: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {},
        "julia": None,
    }
    for pkg in ("numpy", "scipy", "torch", "sympy", "pytest", "biolaser_twin"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info["packages"][pkg] = "not_installed"

    julia_bin = shutil.which("julia")
    if julia_bin:
        res = subprocess.run([julia_bin, "--version"], capture_output=True, text=True, check=False)
        info["julia"] = res.stdout.strip()

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
