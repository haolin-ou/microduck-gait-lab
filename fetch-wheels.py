import hashlib
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

engine = Path.home() / "microduck-training-studio/engines/official_0151"
destination = Path(__file__).resolve().parent / "wheels"
destination.mkdir(exist_ok=True)
uv = Path.home() / ".local/bin/uv"
with (engine / "uv.lock").open("rb") as lock:
    packages = tomllib.load(lock)["package"]
names = {"torch", "triton", "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
         "nvidia-cusolver-cu12", "nvidia-cusparse-cu12", "nvidia-cusparselt-cu12",
         "nvidia-cufft-cu12", "nvidia-nccl-cu12"}
wheels = {}
for package in packages:
    if package["name"] not in names:
        continue
    for wheel in package.get("wheels", []):
        filename = wheel["url"].rsplit("/", 1)[-1]
        if "manylinux" in filename and "x86_64" in filename and ("-cp312-" in filename or "-py3-" in filename):
            wheels[package["name"]] = wheel
if wheels.keys() != names:
    sys.exit("Missing locked wheels: " + str(names - wheels.keys()))

def download(wheel):
    url = wheel["url"]
    filename = url.rsplit("/", 1)[-1]
    final = destination / filename
    partial = final.with_suffix(".partial")
    for attempt in range(1, 16):
        if final.exists():
            candidate = final
        else:
            print(f"{filename}: attempt {attempt}, existing bytes {partial.stat().st_size if partial.exists() else 0}", flush=True)
            code = subprocess.call(["curl", "-fLsS", "--connect-timeout", "20",
                                    "--max-time", "360", "--speed-limit", "1024",
                                    "--speed-time", "75", "-C", "-", "-o", partial, url])
            if code and (not partial.exists() or partial.stat().st_size != wheel["size"]):
                continue
            candidate = partial
        with candidate.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if "sha256:" + digest != wheel["hash"]:
            sys.exit(f"Hash mismatch: {filename}")
        if candidate == partial:
            partial.rename(final)
        print(f"Verified {filename}", flush=True)
        return
    raise RuntimeError(f"Could not complete {filename}")

with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(download, wheels.values()))
subprocess.run([uv, "pip", "install", "--python", engine / ".venv/bin/python",
                "--no-deps", "--no-index", "--find-links", destination,
                *sorted(names)], cwd=engine, check=True)
