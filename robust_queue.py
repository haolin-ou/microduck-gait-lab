"""Queue full CPU evaluations for qualified candidates while the next policy trains."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from screen_walk import ENGINE, ROOT, PY, train
from audit_walk import audit


def sweep(request, folder):
    audit(folder)
    subprocess.run([PY, ROOT / "push_sweep.py", "--workers", "3", "--request", request,
                    "--onnx", folder / "walk.onnx"], cwd=ENGINE, check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2"))
    result = json.loads((folder / "walk.sweep.json").read_text())
    print(request.name, result["passed"], "/360", flush=True)
    if result["passes"]:
        audit(folder, extended=True)
        return True
    return False


if __name__ == "__main__":
    jobs = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for path in sys.argv[1:]:
            if any(job.done() and job.result() for job in jobs):
                break
            request = Path(path).resolve()
            cfg = json.loads(request.read_text())
            if train(request):
                run, = (ROOT / "exports").glob("*_" + cfg["run_name"])
                model, = run.glob("*/walk.onnx")
                jobs.append(pool.submit(sweep, request, model.parent))
        for job in jobs:
            job.result()
