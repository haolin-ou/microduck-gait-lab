import argparse
import json
import re
import zipfile
from pathlib import Path

from training.deployment import deployment_contract
from training.model_package import model_package
from training.official_spec import REVISION, TRAINING_ADAPTER_REVISION
from training.runtime_adapter import main

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=int, help="Iteration number of a saved checkpoint")
parser.add_argument("--check-receipt", action="store_true", help="Check the recorded training config before a checkpoint exists")
parser.add_argument("--request", type=Path, default=Path(__file__).with_name("walk-training-2080ti.json"))
args = parser.parse_args()
if not args.check_receipt and (args.checkpoint is None or args.checkpoint < 1000):
    parser.error("Use --check-receipt or specify a saved iteration >= 1000")

directory = Path(__file__).resolve().parent
request = json.loads(args.request.read_text(encoding="utf-8"))
log = (directory / "walk-training.local.log").read_text(encoding="utf-8", errors="replace")
receipt = None
prefix = "MICRODUCK_ADAPTER "
for line in log.splitlines():
    if line.startswith(prefix) and '"kind": "effective_config"' in line:
        event = json.loads(line[len(prefix):])
        if event.get("kind") == "effective_config" and event["data"].get("run_name") == request["run_name"]:
            receipt = event["data"]
if receipt is None:
    raise SystemExit("No effective config receipt matched this training run.")
if receipt["num_envs"] != request["num_envs"] or receipt["iterations"] != request["iterations"]:
    raise SystemExit("The effective config diverged from the saved request.")

snapshot = receipt["resolved"]
export_request = {
    **request,
    "op": "export",
    "baseline_pin": {"revision": REVISION},
    "training_adapter_revision": TRAINING_ADAPTER_REVISION,
    "policy_parameters": request,
    "source_training_snapshot": snapshot,
    "source_training_snapshot_kind": "training_run_readback",
}
if args.check_receipt:
    contract = deployment_contract(export_request, snapshot)
    print(json.dumps({
        "run": request["run_name"],
        "role": contract["role"],
        "slot": contract["slot"],
        "control_hz": contract["control_hz"],
        "training_snapshot_sha256": contract["training_snapshot"]["sha256"],
        "deployment_verified": False,
    }, indent=2))
    raise SystemExit(0)

engine = Path.home() / "microduck-training-studio/engines/official_0151"
root = (engine / "logs/rsl_rl/velocity").resolve()
run_dirs = re.findall(r"Logging experiment in directory:\s*(logs/rsl_rl/velocity/\S+)", log)
matches = [(engine / run).resolve() for run in run_dirs if run.endswith("_" + request["run_name"])]
if not matches or not matches[-1].is_relative_to(root):
    raise SystemExit("Could not locate a training log directory for the recorded run.")
run = matches[-1]
checkpoint = run / f"model_{args.checkpoint}.pt"
if not checkpoint.is_file() or not zipfile.is_zipfile(checkpoint):
    raise SystemExit(f"No complete checkpoint at {checkpoint}.")
output = directory / "exports" / run.name / str(args.checkpoint)
output.mkdir(parents=True, exist_ok=True)
export_request.update(
    checkpoint=str(checkpoint),
    source_iteration=args.checkpoint,
    export_path=str(output / "walk.onnx"),
)
main(export_request)

policy = Path(export_request["export_path"])
manifest = json.loads(policy.with_suffix(".manifest.json").read_text(encoding="utf-8"))
archive = policy.with_suffix(".zip")
if archive.exists():
    archive.unlink()
bundle = model_package({
    "artifact": str(policy),
    "sha256": manifest["onnx_sha256"],
    "checkpoint": str(checkpoint),
    "training_request": {**request, "source_iteration": args.checkpoint},
})
temporary = archive.with_suffix(".zip.tmp")
temporary.write_bytes(bundle)
temporary.replace(archive)
print(f"Verified deployment package: {archive}", flush=True)
