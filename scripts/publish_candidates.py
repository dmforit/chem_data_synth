"""Supervise the bounded run and publish complete data shards to GitHub."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import sleep, time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "candidates_300k"
TOPICS = ("penicillins", "spice_actives", "industrial_foamers")
REMOTE = "https://github.com/dmforit/chem_data_synth.git"
SOURCE = ("README.md", ".gitignore", "scripts/candidate_chemistry.py", "scripts/candidate_validation.py",
          "scripts/run_candidates.py", "scripts/publish_candidates.py", "scripts/test_candidates.py")
AUTHOR = ("-c", "user.name=Дмитрий", "-c", "user.email=58175969+dmforit@users.noreply.github.com")


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")


def git(args, stop, capture=False, check=True):
    budget = min(60.0, stop - time())
    if budget <= 0:
        raise TimeoutError("Publication deadline reached")
    return subprocess.run(
        ["git", *args], cwd=ROOT, timeout=budget, check=check, text=True, encoding="utf-8",
        errors="replace", capture_output=capture,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"},
    )


def manifest(status, start, stop, target, scratch):
    files = []
    counts = {group: {"near": 0, "far": 0, "iupac_verified": 0} for group in TOPICS}
    for group in TOPICS:
        for path in sorted((OUTPUT / group).glob("part-*.csv.gz")):
            with path.open("rb") as stream:
                hash_value = hashlib.file_digest(stream, "sha256").hexdigest()
            near = far = named = 0
            with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["group"] != group or row["stratum"] not in {"near", "far"}:
                        raise ValueError(f"Unexpected data in {path}")
                    near += row["stratum"] == "near"
                    far += row["stratum"] == "far"
                    named += row["iupac_status"] == "opsin_verified"
            if near != far:
                raise ValueError(f"Unbalanced shard: {path}")
            counts[group]["near"] += near
            counts[group]["far"] += far
            counts[group]["iupac_verified"] += named
            files.append({"file": path.relative_to(ROOT).as_posix(), "rows": near + far, "sha256": hash_value})
    total = sum(row["near"] + row["far"] for row in counts.values())
    if any(row["near"] > target for row in counts.values()):
        raise ValueError("A published group exceeds its requested count")
    data = {
        "status": status, "started_utc": iso(start), "hard_deadline_utc": iso(stop),
        "checkpoint_utc": iso(time()), "target_per_group_per_stratum": target,
        "total": total, "groups": counts, "openai_api_limit_usd": 15, "openai_api_spend_usd": 0,
        "files": files,
    }
    worker_status = scratch / "worker.json"
    if status != "running" and worker_status.exists():
        data["generation"] = json.loads(worker_status.read_text(encoding="utf-8"))
    return data


def checkpoint(status, args, scratch, include_code=False):
    data = manifest(status, args.start_epoch, args.deadline_epoch, args.target, scratch)
    if status == "target_reached" and data["total"] != 6 * args.target:
        raise ValueError("The requested output is incomplete")
    files = [entry["file"] for entry in data["files"]]
    panel = OUTPUT / "reference_panel.csv"
    if panel.exists():
        files.append(panel.relative_to(ROOT).as_posix())
    path = OUTPUT / "manifest.json"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
    files.append(path.relative_to(ROOT).as_posix())
    if include_code:
        files.extend(SOURCE)
    allowed = set(files)
    staged = git(["diff", "--cached", "--name-only"], args.deadline_epoch, capture=True).stdout.splitlines()
    if set(staged) - allowed:
        raise RuntimeError("The Git index contains unrelated staged files")
    git(["add", "--", *files], args.deadline_epoch)
    git([*AUTHOR, "commit", "-m", f"Publish candidate dataset: {data['total']:,} structures ({status})"],
        args.deadline_epoch)
    push_and_verify(args.deadline_epoch)
    print(f"Published {data['total']:,} structures with {status} status.", flush=True)


def push_and_verify(stop):
    git(["push", "origin", "HEAD:main"], stop)
    head = git(["rev-parse", "HEAD"], stop, capture=True).stdout.strip()
    remote = git(["ls-remote", "origin", "refs/heads/main"], stop, capture=True).stdout.split()
    if not remote or remote[0] != head:
        raise RuntimeError("GitHub did not report the expected commit")
    return head


def checkpoint_with_retry(status, args, scratch, include_code=False):
    try:
        checkpoint(status, args, scratch, include_code)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(f"Checkpoint failed ({error}). Local complete shards are retained.", flush=True)
        if status == "running":
            return
        # A committed checkpoint can be pushed again directly after a transient connection error.
        if time() + 8 < args.deadline_epoch:
            sleep(4)
            pending = git(["status", "--porcelain", "--", "data/candidates_300k"],
                          args.deadline_epoch, capture=True).stdout.strip()
            if not pending:
                push_and_verify(args.deadline_epoch)
                return
            checkpoint(status, args, scratch, include_code)
        else:
            raise


def stop_worker(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, timeout=8, check=False)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=8)


def run(args):
    work_stop = args.deadline_epoch - 125
    if not time() < work_stop or args.deadline_epoch - args.start_epoch > 6 * 3600:
        raise ValueError("The requested deadline does not leave a valid run window")
    scratch = ROOT / ".venv" / "candidate_run"
    scratch.mkdir(parents=True, exist_ok=True)
    if (scratch / "worker.json").exists():
        (scratch / "worker.json").unlink()
    if git(["branch", "--show-current"], args.deadline_epoch, capture=True).stdout.strip() != "main":
        raise ValueError("Publication requires the local main branch")
    if git(["remote", "get-url", "origin"], args.deadline_epoch, capture=True).stdout.strip() != REMOTE:
        raise ValueError("Unexpected GitHub remote")
    checkpoint_with_retry("running", args, scratch, include_code=True)
    next_checkpoint = args.start_epoch + 3600
    process = None
    status = "generation_error"
    restarts = 0
    worker_status = scratch / "worker.json"
    command = [
        sys.executable, "-X", "utf8", "-u", str(ROOT / "scripts" / "run_candidates.py"),
        "--out", str(OUTPUT), "--status", str(worker_status), "--chembl", str(args.chembl),
        "--target", str(args.target), "--stop-epoch", str(work_stop - 20),
    ]
    if args.java:
        command.extend(("--java", str(args.java)))
    try:
        while time() < work_stop:
            if process is None:
                if args.chembl.is_file() and args.chembl.stat().st_size == 292_540_141:
                    process = subprocess.Popen(command, cwd=ROOT, start_new_session=os.name != "nt")
            elif process.poll() is not None:
                if worker_status.exists():
                    recorded = json.loads(worker_status.read_text(encoding="utf-8"))
                    status = recorded["status"]
                if process.returncode == 0:
                    break
                if restarts >= 2 or time() > work_stop - 180:
                    break
                restarts += 1
                print(f"Generation error. Resuming from complete shards (retry {restarts}).", flush=True)
                process = None
            if time() >= next_checkpoint:
                checkpoint_with_retry("running", args, scratch)
                next_checkpoint += 3600
            sleep(min(5.0, max(0.0, work_stop - time())))
        else:
            status = "generation_deadline_reached"
    finally:
        if process is not None:
            stop_worker(process)
        checkpoint_with_retry(status, args, scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chembl", required=True, type=Path)
    parser.add_argument("--java", type=Path)
    parser.add_argument("--start-epoch", required=True, type=float)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--target", default=50_000, type=int)
    args = parser.parse_args()
    if not 1 <= args.target <= 50_000:
        parser.error("target must be 1..50000 per stratum")
    run(args)


if __name__ == "__main__":
    main()
