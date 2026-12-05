"""RunPod GraphQL provisioning and spending ledger."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import urllib.error

from runpod_idle_guard import _graphql, call_pod_action

STAGE_CAP = float(os.environ.get("RUNPOD_STAGE_CAP", "1.20"))  # hard cap in USD per ledger directory (override only on explicit approval)
MAX_RATE = float(os.environ.get("RUNPOD_MAX_RATE", "0.70"))  # usd per hour


def account(key: str) -> dict:
    """Read current balance and all pods, including stopped pods."""
    return query(key, """{ myself { clientBalance currentSpendPerHr pods {
      id name desiredStatus costPerHr machine { gpuDisplayName }
      runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort } }
    } } }""")["myself"]


def query(key: str, request: str) -> dict:
    """Require a valid GraphQL result."""
    response = _graphql(request, key)
    if response.get("errors"):
        raise ValueError(response["errors"])
    return response["data"]


def credential() -> str:
    """Load the local credential without printing it."""
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    config = (Path.home() / ".runpod/config.toml").read_text()
    match = re.search(r"""apikey\s*=\s*['"]([^'"]+)""", config)
    if match is None:
        raise ValueError("missing runpod api key")
    return match[1]


def budget_deadline(start: float, budget: float, rate: float) -> int:
    """Reserve five minutes for teardown and billing uncertainty."""
    return int(start + min(budget / rate * 3600 - 300, float(os.environ.get("RUNPOD_MAX_HOURS", "4")) * 3600))


def spend(path: Path) -> float:
    """Read the cumulative confirmed account balance change."""
    if not path.exists():
        return 0.0
    return sum(row["usd"] for row in map(json.loads, path.read_text().splitlines()))


def placed_pod(key: str, name: str, image: str, disk: int, ssh_key: str, location: str, gpu: str, rate: float) -> dict:
    """Try the quoted Secure A5000 in a specific v2 catalog data center."""
    body = dict(name=name, image=image, disk=disk, cloud="SECURE", dataCenterIds=[location],
                gpu=dict(id=gpu, count=1), ports=["22/tcp"], startSsh=True,
                env=dict(PUBLIC_KEY=ssh_key))
    req = urllib.request.Request("https://api.runpod.io/v2/pods", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            pod = json.load(response)
    except urllib.error.HTTPError as exc:
        error = exc.read().decode()[:400]
        raise ValueError(f"placement declined {exc.code} {error}") from None
    return dict(id=pod["id"], costPerHr=pod.get("costPerHr") or rate)


def provision(key: str, state: Path, ledger: Path, image: str, disk: int, ssh_key: str) -> None:
    """Find an empty account and deploy within the cumulative stage ceiling."""
    if state.exists():
        raise ValueError("tracked pod already exists")
    before = account(key)
    ours = [row for row in before["pods"] if row["name"].startswith("chameleon-")]
    if ours:
        raise ValueError("a chameleon pod already exists")
    # other projects may share the account: their spend must not be booked here
    foreign = sorted(row["id"] for row in before["pods"])
    budget = min(float(os.getenv("RUNPOD_BUDGET", str(STAGE_CAP))), STAGE_CAP) - spend(ledger)
    catalog = query(key, "{ gpuTypes { id communityPrice securePrice } }")["gpuTypes"]
    prices = {row["id"]: row for row in catalog}
    attempt = (
        ("NVIDIA A40", "COMMUNITY"),
        ("NVIDIA L40S", "COMMUNITY"),
        ("NVIDIA L40S", "SECURE"),
        ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "SECURE"),
        ("NVIDIA L40", "COMMUNITY"),
        ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
        ("NVIDIA RTX PRO 5000 Blackwell", "COMMUNITY"),
        ("NVIDIA RTX A5000", "COMMUNITY"),
        ("NVIDIA GeForce RTX 3090", "COMMUNITY"),
        ("NVIDIA RTX A6000", "COMMUNITY"),
        ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
        ("NVIDIA RTX A5000", "SECURE"),
        ("NVIDIA A40", "SECURE"),
    )
    location = os.environ.get("RUNPOD_SECURE_DC")
    for gpu, cloud in attempt:
        if location and cloud != "SECURE":
            continue
        rate = prices.get(gpu, {}).get(f"{cloud.lower()}Price")
        if os.getenv("RUNPOD_CLOUD") and os.environ["RUNPOD_CLOUD"] != cloud:
            continue
        if os.getenv("RUNPOD_GPU") and os.environ["RUNPOD_GPU"] != gpu:
            continue
        if not rate or rate > MAX_RATE or budget_deadline(time.time(), budget, rate + 0.03) - time.time() < 600:
            continue
        start = time.time()
        name = f"chameleon-v2-{time.time_ns()}"
        record = dict(name=name, start=start, deadline=budget_deadline(start, budget, rate + 0.03),
                      balance=before["clientBalance"], gpu=gpu, cloud=cloud, rate=rate,
                      budget=budget, foreign=foreign)
        state.write_text(json.dumps(record))
        quote = json.dumps
        request = f"""mutation {{ podFindAndDeployOnDemand(input:{{
           cloudType:{cloud}, gpuTypeId:{quote(gpu)}, gpuCount:1,
           volumeInGb:0, containerDiskInGb:{disk}, minVcpuCount:6, minMemoryInGb:30,
           imageName:{quote(image)}, name:{quote(name)}, supportPublicIp:true,
           startSsh:true, ports:"22/tcp",
           env:[{{key:"PUBLIC_KEY",value:{quote(ssh_key)}}}]
        }}) {{ id costPerHr }} }}"""
        if location:
            pod = placed_pod(key, name, image, disk, ssh_key, location, gpu, rate)
            response = {}
        else:
            response = _graphql(request, key)
            pod = (response.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod is None:
            existing = next((row for row in account(key)["pods"] if row["name"] == name), None)
            if existing is not None:
                pod = existing
            else:
                errors = str(response.get("errors", []))
                if not re.search(r"(no.*(machine|gpu|instance|capacity)|unavailable|out of stock)",
                                 errors, re.IGNORECASE):
                    raise ValueError(errors or "unexpected deploy response")
                state.unlink()
                print(f"unavailable {gpu} {cloud}", file=sys.stderr)
                continue
        record["id"] = pod["id"]
        record["rate"] = pod["costPerHr"]
        record["deadline"] = budget_deadline(start, budget, max(rate, record["rate"]) + 0.03)
        state.write_text(json.dumps(record))
        print(json.dumps(record))
        return
    raise ValueError("no gpu tier with capacity and budget")


def terminate(key: str, state: Path, ledger: Path) -> None:
    """Terminate the tracked pod, verify its absence, and record spend."""
    if not state.exists():
        print(json.dumps(account(key), indent=2))
        return
    record = json.loads(state.read_text())
    pods = account(key)["pods"]
    pod = next((row for row in pods if row["name"] == record["name"]), None)
    if pod is not None:
        call_pod_action("terminate", pod["id"], key)
    for _ in range(12):
        after = account(key)
        if not any(row["name"] == record["name"] for row in after["pods"]):
            break
        time.sleep(5)
    else:
        raise ValueError("pod still present after termination")
    end = time.time()
    if "id" not in record and pod is None:
        state.unlink()
        print(json.dumps(after, indent=2))
        return
    if pod is not None:
        record["id"] = pod["id"]
    minutes = (end - record["start"]) / 60
    delta = max(0.0, record["balance"] - after["clientBalance"])
    shared = bool(record.get("foreign")) or bool(after["pods"])
    # with other pods billing on the account the balance delta includes them: book rate x runtime (+ disk margin)
    usd = (record["rate"] + 0.03) * minutes / 60 if shared else delta
    with ledger.open("a") as stream:
        row = record | dict(end=end, runtime_minutes=minutes, usd=usd, balance_delta=delta, shared=shared)
        stream.write(json.dumps(row) + "\n")
    state.unlink()
    print(json.dumps(after, indent=2))


def main() -> None:
    """Dispatch provisioning, inventory, and teardown operations."""
    action, state_arg, ledger_arg, *args = sys.argv[1:]
    state, ledger = Path(state_arg), Path(ledger_arg)
    key = credential()
    if action == "status":
        print(json.dumps(account(key), indent=2))
    elif action == "key":
        sys.stdout.write(key)
    elif action == "spend":
        print(f"{spend(ledger):.9f}")
    elif action == "up":
        provision(key, state, ledger, args[0], int(args[1]), args[2])
    elif action == "down":
        terminate(key, state, ledger)
    elif action == "watchdog":
        while state.exists():
            delay = json.loads(state.read_text())["deadline"] - time.time()
            if delay <= 0:
                if subprocess.run([args[0], "down"]).returncode == 0:
                    break
            time.sleep(max(1, min(30, delay)))


if __name__ == "__main__":
    main()
