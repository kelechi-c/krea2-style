"""Launch on an already assigned A100, follow the guarded job, and verify its output."""

from __future__ import annotations

from argparse import ArgumentParser
from decimal import Decimal
from hashlib import file_digest, md5
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen
import json
import os
import re
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/content/out/krea2_style_lora")
CODE = Path("/content/chameleon")
OUT = ROOT / "runs/krea2_style_lora"
PHASE1 = ROOT / "runs/krea2_phase1_ab"
HUB = "https://huggingface.co/tensorkelechi/krea2-style-lora"
CHUNK = 24_000_000
FUSE = 149 * 60
REQUIRED = {"krea2_style_lora.safetensors", "lora_vs_phase1_sheet.jpg", "lora_dial_sheet.jpg",
            "summary.json", "records.json", "config.json"}

WORKER = '''
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tarfile

signal.signal(signal.SIGHUP, signal.SIG_IGN)
out = Path("/content/out/krea2_style_lora")
results = out / "results"
results.mkdir()
status = "FAIL"
try:
    specs = {"diffusers": "0.43.0", "transformers": "5.24.1", "accelerate": "1.16.0",
             "sentencepiece": None, "open_clip_torch": None, "safetensors": None}
    needed = []
    for package, pin in specs.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed is None or pin and installed != pin:
            needed.append(package if pin is None else f"{package}=={pin}")
    if needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)
    subprocess.run([sys.executable, "scripts/colab_krea2_style_lora.py", "--output", str(results)], check=True)
    status = "OK"
finally:
    # Prepare a bounded-transfer fallback before marking the job done.
    archive = out / "results.tar"
    files = [path for path in sorted(results.rglob("*")) if path.is_file()]
    hashes = {str(path.relative_to(results)): sha256(path.read_bytes()).hexdigest() for path in files}
    with tarfile.open(archive, "w") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(results)))
    chunks = []
    with archive.open("rb") as reader:
        while chunk := reader.read(24000000):
            part = f"result.part{len(chunks):03d}"
            (out / part).write_bytes(chunk)
            chunks.append(part)
    receipt = out / "receipt.json"
    receipt.write_text(json.dumps({"status": status, "sha256": hashes, "chunks": chunks}, indent=2))
    temp = out / "JOB_DONE.tmp"
    temp.write_text(status)
    temp.replace(out / "JOB_DONE")
'''

STATUS = '''
from pathlib import Path
out = Path("/content/out/krea2_style_lora")
log = out / "worker.log"
lines = log.read_text(errors="replace").splitlines() if log.exists() else []
print("\\n".join(lines[-5:]))
done = out / "JOB_DONE"
print("style lora status", done.read_text().strip() if done.exists() else "running")
'''


def checksum(path: Path) -> str:
    """Hash a file without loading the whole archive into memory."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bundle(path: Path) -> None:
    """Pack the exact code and 24 verified Phase 1 comparison renders."""
    records = json.loads((PHASE1 / "records.json").read_text())
    images = [PHASE1 / row["path"] for row in records["ab"]
              if row["arm"] in ("base_no_style", "slot_b_pre_txtfusion")]
    if len(images) != 24:
        raise ValueError("expected 24 phase 1 comparison images")
    files = [ROOT / name for name in ("scripts/colab_krea2_style_lora.py", "scripts/krea2_phase1_model.py",
                                     "src/chameleon/judges.py", "runs/krea2_style_refs/metadata.jsonl",
                                     "runs/krea2_style_refs/pairs_eval.jsonl", "runs/krea2_style_refs/pairs_train.jsonl")]
    with tarfile.open(path, "w:gz") as tar:
        for file in files + images + [PHASE1 / "config.json", PHASE1 / "records.json"]:
            tar.add(file, arcname=str(file.relative_to(ROOT)))


def remote_program(session: str, source: str, temp: Path) -> str:
    """Execute a short, bounded Colab kernel cell."""
    path = temp / "cell.py"
    path.write_text(source)
    result = subprocess.run(["colab", "exec", "-s", session, "-f", str(path)], timeout=55,
                            check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout.strip()


def bootstrap(started: float) -> str:
    """Create the work area and arm Colab's in-kernel guard before uploading."""
    guard = (ROOT / "tools/colab_guard.py").read_text()
    return f'''
from argparse import Namespace
from pathlib import Path
from google.colab import runtime
import importlib.util
import subprocess
import threading
import time
out = Path({str(REMOTE)!r})
code = Path({str(CODE)!r})
out.mkdir(parents=True, exist_ok=False)
(code / "tools").mkdir(parents=True, exist_ok=True)
Path("/hf").mkdir(parents=True, exist_ok=True)
guard_file = code / "tools/colab_guard.py"
guard_file.write_text({guard!r})
spec = importlib.util.spec_from_file_location("style_lora_guard", guard_file)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
args = Namespace(pid=None, pid_file=out / "worker.pid", exit_file=out / "JOB_DONE",
                 log_file=out / "worker.log", max_hours={FUSE / 3600!r}, stall_min=12, grace_sec=600,
                 elapsed_sec=max(0, time.time() - {started!r}), cleanup_paths="/hf/token")
threading.Thread(target=guard.run, args=(args, runtime.unassign), daemon=True).start()
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
if "A100" not in gpu:
    args.exit_file.write_text("FAIL")
    runtime.unassign()
    raise RuntimeError(f"requires a100, found {{gpu}}")
print("guard armed", gpu.strip())
'''


def start_worker(parts: list[str], expected: str) -> str:
    """Build the cell that verifies the uploaded bundle and starts the detached worker."""
    return f'''
from hashlib import md5, file_digest
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tarfile
out, code = Path({str(REMOTE)!r}), Path({str(CODE)!r})
bundle = out / "input.tar.gz"
with bundle.open("wb") as stream:
    for name in {parts!r}:
        part = out / name
        with part.open("rb") as reader:
            shutil.copyfileobj(reader, stream)
        part.unlink()
with bundle.open("rb") as stream:
    if file_digest(stream, md5).hexdigest() != {expected!r}:
        raise RuntimeError("input bundle checksum mismatch")
with tarfile.open(bundle) as archive:
    archive.extractall(code, filter="data")
token = Path("/hf/token")
token.chmod(0o600)
worker = out / "worker.py"
worker.write_text({WORKER!r})
env = dict(os.environ, HF_HOME="/hf", HF_TOKEN_PATH=str(token), PYTHONUNBUFFERED="1",
           PYTHONPATH=str(code / "src"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           CHAMELEON_K2_GUARDED="1")
with (out / "worker.log").open("wb") as log:
    job = subprocess.Popen([sys.executable, str(worker)], cwd=code, env=env, start_new_session=True,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
(out / "worker.pid").write_text(str(job.pid))
print("worker started", job.pid)
'''


def upload_bundle(session: str, data: Path, temp: Path) -> list[str]:
    """Upload chunks below the Colab per-file cap."""
    parts = []
    with data.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            name = f"input.part{len(parts):03d}"
            path = temp / name
            path.write_bytes(chunk)
            subprocess.run(["colab", "upload", "-s", session, str(path), str(REMOTE / name)], check=True, timeout=120)
            parts.append(name)
    return parts


def wait_for_job(session: str, temp: Path, deadline: float) -> None:
    """Follow the receipt with bounded polling and tolerate kernel transport errors."""
    while time.time() < deadline:
        try:
            status = remote_program(session, STATUS, temp)
            print(status, flush=True)
            if any(marker in status for marker in ("style lora status OK", "style lora status FAIL")):
                return
        except (subprocess.SubprocessError, OSError) as error:
            print(f"colab poll retry: {error}", flush=True)
        time.sleep(min(25, max(0, deadline - time.time())))
    raise TimeoutError("colab job reached its watchdog deadline")


def download(session: str, remote: Path, local: Path) -> None:
    """Pull a small Colab file with bounded retries."""
    for attempt in range(3):
        try:
            subprocess.run(["colab", "download", "-s", session, str(remote), str(local)], check=True, timeout=55)
            return
        except (subprocess.SubprocessError, OSError):
            if attempt == 2:
                raise


def collect(session: str, temp: Path) -> str:
    """Verify Hub copies first and recover any missing files from Colab chunks."""
    receipt_file = temp / "receipt.json"
    download(session, REMOTE / receipt_file.name, receipt_file)
    receipt = json.loads(receipt_file.read_text())
    entries = receipt["sha256"]
    staged = temp / "verified"
    staged.mkdir()
    hub_complete = True
    for name, expected in entries.items():
        path = staged / name
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urlopen(f"{HUB}/resolve/main/{quote(name)}", timeout=30) as response, path.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if checksum(path) != expected:
                hub_complete = False
                break
        except (OSError, URLError):
            hub_complete = False
            break
    if not hub_complete:
        archive = temp / "results.tar"
        with archive.open("wb") as stream:
            for name in receipt["chunks"]:
                part = temp / name
                download(session, REMOTE / name, part)
                with part.open("rb") as reader:
                    shutil.copyfileobj(reader, stream)
        with tarfile.open(archive) as tar:
            tar.extractall(staged, filter="data")
    for name, expected in entries.items():
        if checksum(staged / name) != expected:
            raise RuntimeError(f"downloaded output checksum differs: {name}")
    if receipt["status"] == "OK":
        if not REQUIRED <= entries.keys() or json.loads((staged / "summary.json").read_text())["status"] != "complete":
            raise RuntimeError("incomplete final output")
        if not hub_complete:
            # Local copies have been verified even if the Hub read path was unavailable.
            print("verified final artifacts using colab downloads", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in entries:
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged / name, path)
    shutil.copy2(receipt_file, OUT / ("receipt.json" if receipt["status"] == "OK" else "partial-receipt.json"))
    return receipt["status"]


def usage() -> tuple[Decimal, int]:
    """Read the account balance and provider assignment count."""
    output = subprocess.check_output(["colab", "usage"], timeout=55, text=True)
    balance = re.search(r"Current balance: ([0-9.]+) compute units", output)
    assignments = re.search(r"Active assignments: (\d+)", output)
    if balance is None or assignments is None:
        raise RuntimeError(f"unexpected colab usage response: {output}")
    return Decimal(balance[1]), int(assignments[1])


def stop(session: str, temp: Path) -> None:
    """Clear the token, stop the named runtime, and check provider state."""
    try:
        remote_program(session, 'from pathlib import Path\nPath("/hf/token").unlink(missing_ok=True)', temp)
    except (subprocess.SubprocessError, OSError) as error:
        print(f"kernel token cleanup unavailable: {error}", flush=True)
    stopped = subprocess.run([str(ROOT / "tools/colab.sh"), "stop"], timeout=55, check=False,
                             env=dict(os.environ, COLAB_SESSION=session))
    balance, active = usage()
    if active:
        raise RuntimeError(f"colab reports {active} active assignments after stop (exit {stopped.returncode})")
    print(f"colab balance {balance:.2f} cu, active assignments {active}", flush=True)


def launch(session: str, started: float, balance_before: Decimal, token: Path, temp: Path) -> None:
    """Start liveness polling, follow the job, and tear down after verification."""
    if time.time() - started >= FUSE:
        raise ValueError("colab runtime is already beyond its deadline")
    if usage()[1] != 1:
        raise RuntimeError("expected exactly one colab assignment")
    OUT.mkdir(parents=True, exist_ok=True)
    liveness_log = (OUT / "liveness.log").open("ab")
    poller = subprocess.Popen([str(ROOT / "tools/poll.sh"), session, str(OUT / "liveness")],
                              stdout=liveness_log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, IDLE_MIN="160", POLL_COLAB_TIMEOUT="55"))
    dispatched = False
    try:
        print(remote_program(session, bootstrap(started), temp), flush=True)
        if not token.is_file():
            raise FileNotFoundError(token)
        package = temp / "input.tar.gz"
        bundle(package)
        with package.open("rb") as stream:
            expected = file_digest(stream, md5).hexdigest()
        parts = upload_bundle(session, package, temp)
        subprocess.run(["colab", "upload", "-s", session, str(token), "/hf/token"], timeout=55, check=True)
        dispatched = True
        try:
            print(remote_program(session, start_worker(parts, expected), temp), flush=True)
        except (subprocess.SubprocessError, OSError) as error:
            print(f"worker launch receipt unavailable: {error}", flush=True)
        wait_for_job(session, temp, started + FUSE)
        status = collect(session, temp)
        stop(session, temp)
        subprocess.run(["colab", "ls"], timeout=55, check=False)
        print(f"colab compute units spent {balance_before - usage()[0]:.2f}", flush=True)
        if status != "OK":
            raise RuntimeError("colab worker failed; verified partial artifacts saved")
    except Exception:
        if not dispatched:
            stop(session, temp)
        raise
    finally:
        if poller.poll() is None:
            poller.terminate()
            poller.wait(timeout=5)
        liveness_log.close()


def main() -> None:
    """Package inputs, launch on an existing A100, or collect an existing job."""
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("bundle")
    pack.add_argument("path", type=Path)
    worker = commands.add_parser("launch")
    worker.add_argument("session")
    worker.add_argument("--allocated-at", required=True, type=float, help="unix time recorded before colab new")
    worker.add_argument("--balance-before", required=True, type=Decimal, help="colab balance before provisioning")
    worker.add_argument("--token-file", type=Path, default=Path.home() / ".cache/huggingface/token")
    pull = commands.add_parser("collect")
    pull.add_argument("session")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="colab-krea2-style-lora-") as path:
        temp = Path(path)
        if args.command == "bundle":
            bundle(args.path)
        elif args.command == "launch":
            launch(args.session, args.allocated_at, args.balance_before, args.token_file, temp)
        else:
            print(collect(args.session, temp), flush=True)


if __name__ == "__main__":
    main()
