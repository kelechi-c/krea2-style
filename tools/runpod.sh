#!/usr/bin/env bash
# runpod toolbox (stage 2 by default; RUNPOD_WORK picks the state / ledger dir). run paths are relative to /content/q.
set -Eeuo pipefail
umask 077

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work="${RUNPOD_WORK:-$root/runs/v2_stage2}"
labels="$root/runs/v2_phase1/labels"
state="$work/.runpod.json"
ledger="$work/runpod_spend.jsonl"
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
mkdir -p "$work"

api() {
    local action=$1
    shift
    python3 "$root/tools/runpod_api.py" "$action" "$state" "$ledger" "$@"
}

connect() {
    local target
    target=$(api status | jq -er --arg id "$(jq -er .id "$state")" '
        .pods[] | select(.id == $id) | .runtime.ports[]? |
        select(.privatePort == 22 and .isIpPublic) | [.ip,.publicPort] | @tsv')
    read -r host port <<< "$target"
}

ssho=(-i "$key" -o BatchMode=yes -o StrictHostKeyChecking=accept-new
      -o UserKnownHostsFile="$work/.runpod_known_hosts" -o ConnectTimeout=8 -o ServerAliveInterval=15)
shell() {
    ssh "${ssho[@]}" -p "$port" "root@$host" "$@"
}

retry() {
    local attempt
    for attempt in 1 2 3 4 5; do
        "$@" && return
        sleep 6
        connect || true
    done
    return 1
}

remote() {
    shell "cd /content/q && export HF_HOME=/hf PYTHONPATH=/content/q/src:/content/q PIP_CONSTRAINT=/content/out/torch_constraints.txt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $1"
}

sync_to() {
    local destination=${!#} attempt
    local input=("${@:1:$#-1}")
    local ssh_cmd
    printf -v ssh_cmd '%q ' ssh "${ssho[@]}" -p "$port"
    for attempt in 1 2 3; do
        if rsync -az --partial --timeout=30 --exclude=__pycache__ -e "$ssh_cmd" "${input[@]}" "root@$host:$destination"; then
            return
        fi
        sleep 3
        connect
        printf -v ssh_cmd '%q ' ssh "${ssho[@]}" -p "$port"
    done
    return 1
}

put_key() {
    api key | shell 'umask 077; cat > /root/.runpod_key'
}

put_id() {
    jq -jer .id "$state" | shell 'umask 077; cat > /root/.runpod_pod_id'
}

push() {
    sync_to "$root/src" "$root/tools" "$root/scripts" /content/q/
}

push_assets() {
    sync_to "$root/configs" /content/q/
    shell 'mkdir -p /content/out/labels'
    sync_to "$labels/" /content/out/labels/
}

case "${1:-help}" in
up)
    test -s "$HOME/.cache/huggingface/token"
    test -s "$key"
    exec 9>"$work/.runpod_up.lock"
    flock -n 9
    # A failed repeat invocation must leave the existing tracked pod alone.
    test ! -e "$state"
    trap '"$root/tools/runpod.sh" down >&2 || true' ERR
    trap '"$root/tools/runpod.sh" down >&2 || true; exit 1' HUP INT TERM
    api up "${RUNPOD_IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}" "${RUNPOD_DISK_GB:-150}" "$(cat "$key.pub")"
    nohup python3 "$root/tools/runpod_api.py" watchdog "$state" "$ledger" "$root/tools/runpod.sh" </dev/null >>"$work/runpod_watchdog.log" 2>&1 9>&- &
    for _ in {1..30}; do
        if connect && shell true; then
            break
        fi
        sleep 8
    done
    retry shell 'mkdir -p /content/q/tools /content/out /hf && chmod 700 /hf'
    retry scp "${ssho[@]}" -P "$port" "$root/tools/runpod_idle_guard.py" "root@$host:/content/q/tools/"
    retry scp "${ssho[@]}" -P "$port" "$HOME/.cache/huggingface/token" "root@$host:/hf/token"
    # the pod terminates itself through graphql: key and pod id stay root-only, never echoed
    retry put_key
    retry put_id
    retry shell 'chmod 600 /hf/token /root/.runpod_key /root/.runpod_pod_id; python3 /content/q/tools/runpod_idle_guard.py check' | tee -a "$work/runpod_watchdog.log" | grep -q 'AUTH_CHECK: OK.*present=True'
    retry shell "cd /content/q; nohup python3 tools/runpod_idle_guard.py --idle-min 12 --stall-min 25 --max-hours $(jq -er '(.deadline-.start)/3600' "$state") --action terminate --budget-deadline $(jq -er .deadline "$state") --poll-sec 15 </dev/null >/content/out/idle_guard_boot.log 2>&1 &"
    retry shell 'for _ in {1..5}; do test -s /content/out/idle_guard.pid && break; sleep 1; done; kill -0 "$(cat /content/out/idle_guard.pid)"'
    nohup "$root/tools/runpod.sh" watch-guard "$host" "$port" </dev/null >>"$work/runpod_watchdog.log" 2>&1 9>&- &
    retry shell 'command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync)'
    push
    retry remote "pip freeze | grep -iE '^(torch|torchvision|torchaudio|triton|nvidia-).*==' > /content/out/torch_constraints.txt && grep -q '^torch==' /content/out/torch_constraints.txt"
    retry remote "python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'"
    trap - ERR HUP INT TERM
    ;;
status|spend) api "$1";;
down)
    exec 8>"$work/.runpod_down.lock"
    flock 8
    api down
    ;;
watch-guard)
    host=$2
    port=$3
    pod_id=$(jq -er .id "$state")
    while [[ $(jq -r .id "$state" 2>/dev/null) == "$pod_id" ]]; do
        if shell 'test -s /content/out/terminate.request'; then
            "$root/tools/runpod.sh" down && break
        fi
        sleep 15
    done
    ;;
push) connect; push; push_assets;;
push-assets) connect; push_assets;;
run) connect; remote "$2";;
job)
    connect
    [[ $2 =~ ^[A-Za-z0-9_-]+$ ]]
    printf '%s\n' "$3" | shell "cat > /content/out/$2.sh"
    remote "rm -f /content/out/$2.done; nohup bash -c 'echo \$\$ >/content/out/$2.running; bash /content/out/$2.sh; rc=\$?; rm -f /content/out/$2.running; echo \$rc >/content/out/$2.done; exit \$rc' </dev/null >/content/out/$2.log 2>&1 &"
    ;;
put) connect; scp -r "${ssho[@]}" -P "$port" "$2" "root@$host:$3";;
get) connect; scp -r "${ssho[@]}" -P "$port" "root@$host:$2" "$3";;
sync) connect; sync_to "$2" "$3";;
pull)
    connect
    printf -v ssh_cmd '%q ' ssh "${ssho[@]}" -p "$port"
    rsync -az --partial --timeout=60 --exclude=fit_images -e "$ssh_cmd" "root@$host:$2" "$3"
    ;;
*) echo "usage: $0 {up|status|down|spend|push|run|job|put|get|pull}" >&2; exit 2;;
esac
