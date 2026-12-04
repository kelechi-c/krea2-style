#!/usr/bin/env python3
"""Mandatory RunPod pod-side idle, stall, and max-runtime watchdog.

Runs detached inside each RunPod pod using only the Python standard library.
If the GPU stays idle after a job ends, if a running job stalls with 0% GPU
and frozen logs (e.g. network deadlock), or if max pod uptime is reached, this
guard stops (or terminates) the pod directly via RunPod's GraphQL API — even if
the client laptop/SSH connection disappears.

Never prints or logs API keys or tokens.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

GRAPHQL_URL = "https://api.runpod.io/graphql"
def _ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(msg, log_path=None):
    line = f"[{_ts()}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        lp = pathlib.Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_credentials(pod_id_arg=None):
    """Read RunPod API key and Pod ID from /root/.runpod_* or environment."""
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not api_key:
        kp = pathlib.Path("/root/.runpod_key")
        if kp.is_file():
            api_key = kp.read_text(encoding="utf-8").strip()

    pod_id = (pod_id_arg or os.environ.get("RUNPOD_POD_ID", "")).strip()
    if not pod_id:
        pp = pathlib.Path("/root/.runpod_pod_id")
        if pp.is_file():
            pod_id = pp.read_text(encoding="utf-8").strip()
    return api_key, pod_id


def _graphql(query, api_key):
    body = json.dumps({"query": query}).encode("utf-8")
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "chameleon-idle-guard/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_pod_action(action, pod_id, api_key, log_path=None, dry_run=False):
    """Call RunPod GraphQL podStop or podTerminate with retries (never logs key)."""
    if action not in ("stop", "terminate"):
        raise ValueError(f"Unsupported action: {action!r}")
    if not pod_id:
        _log(f"ERROR: cannot execute {action}: missing pod_id", log_path)
        return False
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pod_id):
        _log(f"ERROR: invalid pod_id format", log_path)
        return False

    if action == "stop":
        mutation = f'mutation {{ podStop(input:{{podId:"{pod_id}"}}) {{ id desiredStatus }} }}'
    else:
        mutation = f'mutation {{ podTerminate(input:{{podId:"{pod_id}"}}) }}'

    if dry_run:
        _log(f"DRY-RUN {action}: payload={mutation}", log_path)
        return True

    if not api_key:
        _log(f"ERROR: cannot execute {action}: missing RunPod API key", log_path)
        return False

    last_err = None
    for attempt in range(1, 4):
        try:
            res = _graphql(mutation, api_key)
            _log(f"GraphQL {action}({pod_id}) attempt {attempt}/3 -> {json.dumps(res)[:240]}", log_path)
            if isinstance(res, dict) and not res.get("errors"):
                return True
            last_err = res.get("errors") if isinstance(res, dict) else res
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = repr(e)
            _log(f"GraphQL {action}({pod_id}) attempt {attempt}/3 failed: {str(last_err)[:180]}", log_path)
        if attempt < 3:
            time.sleep(10)

    _log(f"ERROR: GraphQL {action}({pod_id}) failed after 3 attempts: {str(last_err)[:200]}", log_path)
    return False


def get_gpu_util():
    """Return max GPU utilization percent across visible GPUs, or 0 on error."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=10,
            text=True,
        )
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return max(vals) if vals else 0
    except Exception:
        return 0


def _pid_alive(pid):
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def is_job_alive(out_dir):
    """Detect live job via /content/out/*.running PID files."""
    out_p = pathlib.Path(out_dir)
    if out_p.is_dir():
        for rf in out_p.glob("*.running"):
            try:
                txt = rf.read_text(encoding="utf-8").strip()
                pid = int(txt.splitlines()[0]) if txt else -1
            except Exception:
                pid = -1
            if _pid_alive(pid):
                return True, f"pidfile:{rf.name}({pid})"

    return False, "none"


def newest_log_mtime(out_dir):
    """Return (max_mtime, filename) over *.log in out_dir excluding guard logs."""
    out_p = pathlib.Path(out_dir)
    if not out_p.is_dir():
        return 0.0, ""
    best_t, best_n = 0.0, ""
    skip = {"idle_guard.log", "idle_guard_boot.log"}
    for lf in out_p.glob("*.log"):
        if lf.name in skip:
            continue
        try:
            st = lf.stat()
            if st.st_mtime > best_t:
                best_t = st.st_mtime
                best_n = lf.name
        except OSError:
            pass
    return best_t, best_n


def cmd_watch(args):
    api_key, pod_id = load_credentials(args.pod_id)
    out_p = pathlib.Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log)

    if not args.dry_run:
        pid_file = out_p / "idle_guard.pid"
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    _log(
        f"STARTED watch pod={pod_id or 'UNKNOWN'} idle_min={args.idle_min} stall_min={args.stall_min} "
        f"max_hours={args.max_hours} action={args.action} poll_sec={args.poll_sec} dry_run={args.dry_run}",
        log_path,
    )

    t_start = time.monotonic()
    idle_sec = 0.0
    stall_sec = 0.0
    last_log_mt, last_log_name = newest_log_mtime(out_p)
    last_state = None
    poll = 0

    while True:
        time.sleep(args.poll_sec)
        poll += 1
        uptime_sec = time.monotonic() - t_start
        gpu_util = get_gpu_util()
        gpu_busy = gpu_util >= 5
        job_alive, job_src = is_job_alive(out_p)
        cur_mt, cur_name = newest_log_mtime(out_p)
        log_grew = cur_mt > last_log_mt
        if log_grew:
            last_log_mt = cur_mt
            last_log_name = cur_name

        if gpu_busy:
            state = "GPU_BUSY"
            idle_sec = 0.0
            stall_sec = 0.0
        elif job_alive:
            state = "JOB_LOW_GPU"
            idle_sec = 0.0
            if log_grew:
                stall_sec = 0.0
            else:
                stall_sec += args.poll_sec
        else:
            state = "IDLE"
            idle_sec += args.poll_sec
            stall_sec = 0.0

        if state != last_state or poll == 1 or (poll % 5 == 0):
            _log(
                f"HEARTBEAT state={state} gpu={gpu_util}% job={job_src} log={last_log_name or '-'} "
                f"idle={idle_sec/60.0:.1f}/{args.idle_min}m stall={stall_sec/60.0:.1f}/{args.stall_min}m "
                f"up={uptime_sec/3600.0:.2f}/{args.max_hours}h",
                log_path,
            )
            last_state = state

        reason = None
        if idle_sec >= args.idle_min * 60.0:
            reason = f"IDLE ({idle_sec/60.0:.1f}m >= {args.idle_min}m, gpu={gpu_util}%, job={job_src})"
        elif stall_sec >= args.stall_min * 60.0:
            reason = f"STALLED ({stall_sec/60.0:.1f}m >= {args.stall_min}m, gpu={gpu_util}%, job={job_src})"
        elif args.budget_deadline and time.time() >= args.budget_deadline:
            reason = "budget deadline"
        elif uptime_sec >= args.max_hours * 3600.0:
            reason = f"MAX_HOURS ({uptime_sec/3600.0:.2f}h >= {args.max_hours}h)"

        if reason is not None:
            _log(f"TRIGGERING {args.action.upper()} reason={reason}", log_path)
            if args.request_only:
                (out_p / "terminate.request").write_text(reason + "\n")
                return 0
            ok = call_pod_action(args.action, pod_id, api_key, log_path=log_path, dry_run=args.dry_run)
            return 0 if ok else 2


def cmd_action_now(action, args):
    api_key, pod_id = load_credentials(args.pod_id)
    ok = call_pod_action(action, pod_id, api_key, log_path=args.log, dry_run=args.dry_run)
    return 0 if ok else 2


def cmd_check(args):
    api_key, pod_id = load_credentials(args.pod_id)
    if not api_key:
        print("AUTH_CHECK: FAIL missing API key", file=sys.stderr)
        return 2
    res = _graphql("{ myself { clientBalance currentSpendPerHr pods { id name desiredStatus } } }", api_key)
    if res.get("errors"):
        print(f"AUTH_CHECK: FAIL errors={res['errors']}", file=sys.stderr)
        return 2
    me = res["data"]["myself"]
    pod_ids = [p["id"] for p in me.get("pods", [])]
    print(
        f"AUTH_CHECK: OK balance=${me.get('clientBalance', 0):.2f} spend=${me.get('currentSpendPerHr', 0):.3f}/hr "
        f"pod_id={pod_id or '-'} present={pod_id in pod_ids if pod_id else False}"
    )
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="RunPod pod-side idle/stall/max-hours guard")
    sub = ap.add_subparsers(dest="cmd")

    def add_common(p):
        p.add_argument("--pod-id", default=None)
        p.add_argument("--log", default="/content/out/idle_guard.log")
        p.add_argument("--dry-run", action="store_true")

    pw = sub.add_parser("watch", help="watch GPU/jobs/logs and stop/terminate on idle/stall/max-hours")
    add_common(pw)
    pw.add_argument("--idle-min", type=float, default=15.0)
    pw.add_argument("--stall-min", type=float, default=30.0)
    pw.add_argument("--max-hours", type=float, default=6.0)
    pw.add_argument("--request-only", action="store_true")
    pw.add_argument("--budget-deadline", type=float, default=0.0)
    pw.add_argument("--action", choices=("stop", "terminate"), default="stop")
    pw.add_argument("--poll-sec", type=float, default=60.0)
    pw.add_argument("--out-dir", default="/content/out")

    ps = sub.add_parser("stop-now", help="stop pod immediately via GraphQL")
    add_common(ps)

    pt = sub.add_parser("terminate-now", help="terminate pod immediately via GraphQL")
    add_common(pt)

    pc = sub.add_parser("check", help="verify RunPod GraphQL auth from inside pod")
    add_common(pc)

    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["watch", *argv]
    args = ap.parse_args(argv)

    if args.cmd == "watch":
        return cmd_watch(args)
    if args.cmd == "stop-now":
        return cmd_action_now("stop", args)
    if args.cmd == "terminate-now":
        return cmd_action_now("terminate", args)
    if args.cmd == "check":
        return cmd_check(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
