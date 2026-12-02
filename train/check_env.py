# -*- coding: utf-8 -*-
"""newYOLO 环境自检脚本 / environment self-check.

Run:  python check_env.py

Native packages (cv2 / onnxruntime / ultralytics ...) are probed in a
separate process, so a broken DLL crashes only that probe instead of
killing this script.
"""
import os
import platform
import subprocess
import sys
import time

PROBE_CODE = (
    "import importlib, sys\n"
    "name = sys.argv[1]\n"
    "m = importlib.import_module(name)\n"
    "print(getattr(m, '__version__', 'installed'))\n"
    "if name == 'ultralytics':\n"
    "    from ultralytics import YOLO\n"
    "    print('YOLO import: OK')\n"
    "fn = getattr(m, 'get_available_providers', None)\n"
    "if callable(fn):\n"
    "    print('providers: ' + ', '.join(fn()))\n"
)

PACKAGES = [
    "torchvision",
    "numpy",
    "scipy",
    "cv2",
    "yaml",
    "onnx",
    "onnxruntime",
    "psutil",
    "cpuinfo",
    "gradio",
    "safetensors",
    "huggingface_hub",
    "ultralytics",
]


def bar(title):
    print("\n" + "-" * 62)
    print(" " + title)
    print("-" * 62)


def probe(name, timeout=240):
    """Import a package in a child process; return (ok, message)."""
    try:
        res = subprocess.run(
            [sys.executable, "-c", PROBE_CODE, name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout (>%ss) - slow disk or antivirus?" % timeout
    except Exception as exc:  # noqa: BLE001
        return False, "probe error: %s" % exc

    if res.returncode != 0:
        lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
        tail = lines[-1] if lines else "exit code %s" % res.returncode
        return False, "FAILED -> " + tail[:180]
    out = " | ".join(ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip())
    return True, out or "installed"


def main():
    print("=" * 62)
    print(" newYOLO environment check")
    print("=" * 62)
    print("python exe  :", sys.executable)
    print("python ver  :", sys.version.split()[0])
    print("OS          :", platform.platform())
    print("machine     :", platform.machine())
    print("cpu cores   :", os.cpu_count())

    bar("PyTorch (main check)")
    torch_ok = False
    try:
        import torch

        torch_ok = True
        print("torch          :", torch.__version__)
        print("torch build cu :", torch.version.cuda)
        print("cuda available :", torch.cuda.is_available())
        print("threads        :", torch.get_num_threads())
        a = torch.randn(512, 512)
        b = torch.randn(512, 512)
        for _ in range(5):
            a @ b
        t0 = time.perf_counter()
        for _ in range(50):
            a @ b
        dt = (time.perf_counter() - t0) / 50 * 1000
        print("matmul 512x512 : %.2f ms" % dt)
        print("STATUS         : OK")
        if torch.cuda.is_available():
            print("note           : CUDA is available on this machine")
        else:
            print("note           : CPU build - 'cuda False' is NORMAL here")
    except Exception as exc:  # noqa: BLE001
        print("torch FAILED   :", type(exc).__name__, exc)
        print("STATUS         : torch NOT installed -> see 安装步骤.md step 2")

    bar("Other packages")
    missing = []
    for name in PACKAGES:
        ok, msg = probe(name)
        print("%-16s: %s" % (name, msg))
        if not ok:
            missing.append(name)

    bar("Summary")
    if torch_ok and not missing:
        print("ALL GOOD - environment is ready.")
    else:
        if not torch_ok:
            print("[x] torch missing  -> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
        for name in missing:
            print("[x] %s missing/broken -> pip install %s" % (name, name))
        print("Fix the lines above, then run this script again.")

    print("\nDone.")


if __name__ == "__main__":
    main()
