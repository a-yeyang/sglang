"""Run a PD decode-offload comparison in an existing SGLang CUDA environment."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import ExitStack, suppress
from functools import wraps
from http.client import HTTPException
from pathlib import Path

RID_PREFIX = "offload-53749-"
EVENT_FILE = "PD_OFFLOAD_REPRO_EVENT_FILE"
BASELINE_REF = "8f77620bfa727f02697c011b2d7ab7d45481786d"
CHECKOUT = Path(__file__).resolve().parents[2]
MANAGER = "python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probed_scheduler(*args, **kwargs):
    """Install the probes in the actual spawned decode scheduler."""
    from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
        DecodeKVCacheOffloadManager,
    )
    from sglang.srt.managers.scheduler import run_scheduler_process

    offload = DecodeKVCacheOffloadManager.offload_kv_cache
    check_backup = DecodeKVCacheOffloadManager._check_backup_progress
    samples = {}

    with Path(os.environ[EVENT_FILE]).open("a", buffering=1) as events:

        def emit(event, rid, **fields):
            events.write(json.dumps(dict(event=event, rid=rid, **fields)) + "\n")

        @wraps(offload)
        def measured_offload(manager, req):
            rid = req.rid
            if not isinstance(rid, str) or not rid.startswith(RID_PREFIX):
                return offload(manager, req)

            previous_count = manager.request_counter
            started = time.perf_counter_ns()
            submitted = offload(manager, req)
            elapsed = time.perf_counter_ns() - started
            record = samples.setdefault(
                rid,
                {
                    "noop_ns": [],
                    "submit_ns": [],
                    "failed_write_ns": [],
                    "submitted_tokens": 0,
                },
            )
            if submitted:
                record["submit_ns"].append(elapsed)
                host_indices = manager.ongoing_offload[manager.request_counter][1]
                record["submitted_tokens"] += len(host_indices)
            elif manager.request_counter != previous_count:
                record["failed_write_ns"].append(elapsed)
            else:
                record["noop_ns"].append(elapsed)
            if req.finished():
                emit("offload", rid, **samples.pop(rid))
            return submitted

        @wraps(check_backup)
        def measured_backup(manager, finish_count):
            if not finish_count:
                return check_backup(manager, finish_count)

            queue = manager.cache_controller.ack_backup_queue
            get_ack = queue.get

            def record_ack(*args, **kwargs):
                operation = get_ack(*args, **kwargs)
                rid = manager.ongoing_backup[operation.id][0]
                if isinstance(rid, str) and rid.startswith(RID_PREFIX):
                    emit("backup", rid, completed_tokens=operation.completed_tokens)
                return operation

            queue.get = record_ack
            try:
                return check_backup(manager, finish_count)
            finally:
                queue.get = get_ack

        DecodeKVCacheOffloadManager.offload_kv_cache = measured_offload
        DecodeKVCacheOffloadManager._check_backup_progress = measured_backup
        return run_scheduler_process(*args, **kwargs)


def run_decode_worker(arguments):
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    server_args = prepare_server_args(arguments)
    server_args.resolve_once()
    launch_server(server_args, run_scheduler_process_func=probed_scheduler)


def choose_ports(host, port_base):
    """Check the requested ports, or pick five distinct available local ports."""
    with ExitStack() as stack:
        ports = []
        for offset in range(5):
            probe = stack.enter_context(socket.socket())
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port_base + offset if port_base else 0))
            probe.listen()
            ports.append(probe.getsockname()[1])
        return ports


def get_url(port, host):
    return f"http://{host}:{port}"


def wait_ready(workers, settings):
    pending = list(workers)
    deadline = time.monotonic() + settings.startup_timeout
    while pending and time.monotonic() < deadline:
        for worker in workers:
            if worker["process"].poll() is not None:
                raise RuntimeError(f"{worker['role']} exited. See {worker['log']}")
        for worker in pending[:]:
            try:
                with HTTP.open(worker["url"] + "/health", timeout=2):
                    pending.remove(worker)
            except (OSError, HTTPException):
                continue
        if pending:
            time.sleep(0.5)
    if pending:
        raise TimeoutError(
            "Workers did not become ready. See "
            + ", ".join(str(worker["log"]) for worker in pending)
        )


def stop_workers(workers):
    for worker in workers:
        with suppress(ProcessLookupError):
            os.killpg(worker["process"].pid, signal.SIGTERM)
    for worker in workers:
        process = worker["process"]
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=8)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def launch_worker(settings, source, role, port, bootstrap, nccl, arm, storage):
    gpu = settings.prefill_gpu if role == "prefill" else settings.decode_gpu
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTHONPATH": str(source / "python"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": str(storage),
        "SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE": str(settings.stride),
        EVENT_FILE: str(arm / "offload-events.jsonl"),
    }
    if settings.transfer_backend == "mooncake_tcp":
        env.setdefault("MOONCAKE_PROTOCOL", "tcp")
    export = (
        ["-m", "sglang.launch_server"]
        if role == "prefill"
        else [str(Path(__file__).resolve()), "--decode-worker"]
    )
    command = [
        sys.executable,
        *export,
        "--model-path",
        settings.model_path,
        "--host",
        settings.host,
        "--port",
        str(port),
        "--nccl-port",
        str(nccl),
        "--tp-size",
        "1",
        "--disaggregation-mode",
        role,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
        "--disaggregation-transfer-backend",
        settings.transfer_backend,
        "--context-length",
        str(settings.context_length),
        "--max-total-tokens",
        str(settings.max_total_tokens),
        "--max-running-requests",
        "2",
        "--mem-fraction-static",
        str(settings.memory_fraction),
        "--page-size",
        str(settings.page_size),
        "--hicache-size",
        str(settings.hicache_gb),
        "--hicache-storage-backend",
        "file",
        "--random-seed",
        str(settings.seed),
        "--skip-server-warmup",
    ]
    if settings.attention_backend:
        command += ["--attention-backend", settings.attention_backend]
    if role == "prefill":
        command += ["--enable-hierarchical-cache", *settings.prefill_arg]
    else:
        command += [
            "--disaggregation-decode-enable-offload-kvcache",
            "--num-reserved-decode-tokens",
            "128",
            *settings.decode_arg,
        ]
    log = arm / (role + ".log")
    (arm / (role + "-command.json")).write_text(
        json.dumps(command, indent=2) + "\n", encoding="utf-8"
    )
    with log.open("wb") as file:
        process = subprocess.Popen(
            command,
            cwd=source,
            env=env,
            stdout=file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return dict(role=role, process=process, url=get_url(port, settings.host), log=log)


def generate(url, payload, timeout):
    request = urllib.request.Request(
        url + "/generate", payload, {"Content-Type": "application/json"}
    )
    try:
        with HTTP.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read(1024).decode(errors="replace")
        raise RuntimeError(f"{url}/generate returned {error.code}: {body}") from error


def run_request(settings, workers, bootstrap, number):
    rng = random.Random(settings.seed + number)
    rid = f"{RID_PREFIX}{number}"
    common = {
        "rid": rid,
        "input_ids": [
            rng.randrange(settings.token_id_low, settings.token_id_high)
            for _ in range(settings.prompt_tokens)
        ],
        "bootstrap_host": settings.host,
        "bootstrap_port": bootstrap,
        "bootstrap_room": rng.randrange(1 << 62),
    }
    prefill_payload = {
        **common,
        "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
    }
    decode_payload = {
        **common,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": settings.output_tokens,
            "min_new_tokens": settings.output_tokens,
            "ignore_eos": True,
        },
    }
    payloads = [json.dumps(body).encode() for body in (prefill_payload, decode_payload)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        started = time.perf_counter()
        prefill, decode = [
            pool.submit(generate, worker["url"], payload, settings.request_timeout)
            for worker, payload in zip(workers, payloads)
        ]
        reply = decode.result()
        decode_elapsed = time.perf_counter() - started
        prefill_reply = prefill.result()
    ids = reply["output_ids"]
    if len(ids) != settings.output_tokens:
        raise RuntimeError(f"{rid} produced {len(ids)} output IDs")
    return {
        "rid": rid,
        "warmup": number < settings.warmups,
        "decode_response_seconds": decode_elapsed,
        "prefill_cached_tokens": prefill_reply["meta_info"].get("cached_tokens"),
        "decode_cached_tokens": reply["meta_info"].get("cached_tokens"),
        "output_ids": ids,
        "output_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def attach_events(path, requests, timeout):
    deadline = time.monotonic() + timeout
    pending = {request["rid"]: request for request in requests}
    while pending and time.monotonic() < deadline:
        if path.exists():
            lines = path.read_text(encoding="utf-8").rpartition("\n")[0].splitlines()
            stats = {}
            backups = {}
            for line in lines:
                row = json.loads(line)
                if row["event"] == "offload":
                    stats[row["rid"]] = row
                else:
                    backups.setdefault(row["rid"], []).append(row["completed_tokens"])
            for rid, row in stats.items():
                if rid not in pending or len(backups.get(rid, [])) < len(
                    row["submit_ns"]
                ):
                    continue
                request = pending.pop(rid)
                completed = sum(backups.get(rid, []))
                request["offload"] = {
                    "noop_ns": row["noop_ns"],
                    "submit_ns": row["submit_ns"],
                    "failed_write_ns": row["failed_write_ns"],
                    "submitted_tokens": row["submitted_tokens"],
                    "backup_completed_tokens": completed,
                }
                if row["failed_write_ns"]:
                    raise RuntimeError(f"{rid} had unsuccessful device-to-host writes")
                if (
                    not row["noop_ns"]
                    or not row["submit_ns"]
                    or completed != row["submitted_tokens"]
                ):
                    raise RuntimeError(f"{rid} did not exercise both offload paths")
        if pending:
            time.sleep(0.2)
    if pending:
        raise TimeoutError(
            f"Missing offload or storage acknowledgements for {list(pending)}"
        )


def summarize(requests):
    measured = [request for request in requests if not request["warmup"]]
    noops = [ns for request in measured for ns in request["offload"]["noop_ns"]]
    ordered = sorted(noops)
    return {
        "requests": len(measured),
        "noop_calls": len(noops),
        "noop_p50_ns": statistics.median(noops),
        "noop_p95_ns": ordered[round((len(ordered) - 1) * 0.95)],
        "submit_calls": sum(len(row["offload"]["submit_ns"]) for row in measured),
        "submitted_tokens": sum(row["offload"]["submitted_tokens"] for row in measured),
        "backup_completed_tokens": sum(
            row["offload"]["backup_completed_tokens"] for row in measured
        ),
        "decode_response_p50_seconds": statistics.median(
            row["decode_response_seconds"] for row in measured
        ),
    }


def run_arm(settings, source, arm, result):
    arm.mkdir()
    result["manager_sha256"] = hashlib.sha256(
        (source / MANAGER).read_bytes()
    ).hexdigest()
    prefill, decode, bootstrap, prefill_nccl, decode_nccl = choose_ports(
        settings.host, settings.port_base
    )
    requests = result["requests"] = []
    workers = []
    with tempfile.TemporaryDirectory(prefix="hicache-", dir=arm) as storage:
        try:
            for role, port, nccl in (
                ("prefill", prefill, prefill_nccl),
                ("decode", decode, decode_nccl),
            ):
                workers.append(
                    launch_worker(
                        settings,
                        source,
                        role,
                        port,
                        bootstrap,
                        nccl,
                        arm,
                        Path(storage),
                    )
                )
            wait_ready(workers, settings)
            for number in range(settings.warmups + settings.repetitions):
                request = run_request(settings, workers, bootstrap, number)
                requests.append(request)
                print(
                    f"{arm.name} {request['rid']}: {request['decode_response_seconds']:.3f}s",
                    flush=True,
                )
            attach_events(
                arm / "offload-events.jsonl", requests, settings.backup_timeout
            )
            result["summary"] = summarize(requests)
        finally:
            stop_workers(workers)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Use an existing baseline tree")
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--candidate", type=Path, default=CHECKOUT)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--candidate-first", action="store_true")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prefill-gpu", default="0")
    parser.add_argument("--decode-gpu", default="1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port-base", type=int, default=0)
    parser.add_argument("--attention-backend")
    parser.add_argument("--prefill-arg", action="append", default=[])
    parser.add_argument("--decode-arg", action="append", default=[])
    parser.add_argument(
        "--transfer-backend",
        choices=("mooncake_tcp", "mooncake", "nixl"),
        default="mooncake_tcp",
    )
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--max-total-tokens", type=int, default=40000)
    parser.add_argument("--memory-fraction", type=float, default=0.6)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--hicache-gb", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=16384)
    parser.add_argument("--output-tokens", type=int, default=193)
    parser.add_argument("--token-id-low", type=int, default=256)
    parser.add_argument("--token-id-high", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=53749)
    parser.add_argument("--startup-timeout", type=float, default=360)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--backup-timeout", type=float, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.warmups < 0 or args.prompt_tokens < 1:
        parser.error(
            "use positive prompt tokens and repetitions, and nonnegative warmups"
        )
    if (
        args.page_size < 1
        or args.stride < args.page_size
        or args.stride % args.page_size
    ):
        parser.error("--stride must be a positive multiple of --page-size")
    if args.output_tokens <= args.stride:
        parser.error("--output-tokens must exceed --stride to exercise real offload")
    if args.prompt_tokens + args.output_tokens >= args.context_length:
        parser.error("prompt and output tokens must fit within --context-length")
    if args.token_id_low < 0 or args.token_id_low >= args.token_id_high:
        parser.error("set a valid synthetic token ID range for the model")
    return args


def archive_baseline(candidate, ref, directory):
    archive = directory / "baseline.tar"
    export = subprocess.run(
        [
            "git",
            "-C",
            str(candidate),
            "archive",
            "--format=tar",
            f"--output={archive}",
            ref,
            "python",
        ],
        capture_output=True,
        text=True,
    )
    if export.returncode:
        raise RuntimeError(
            f"Cannot archive baseline {ref}. Use a checkout containing that commit "
            f"or pass --baseline /path/to/baseline. {export.stderr.strip()}"
        )
    source = directory / "source"
    with tarfile.open(archive) as files:
        files.extractall(source, filter="data")
    return source


def main():
    settings = parse_args()
    output = settings.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix=output.stem + "-", dir=output.parent))
    result = {
        "settings": vars(settings),
        "artifacts": str(artifacts),
        "arms": {},
    }

    def terminate(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        with ExitStack() as stack:
            source = settings.baseline
            if source is None:
                directory = stack.enter_context(tempfile.TemporaryDirectory())
                source = archive_baseline(
                    settings.candidate, settings.baseline_ref, Path(directory)
                )
            arms = [("baseline", source)]
            if not settings.baseline_only:
                arms.append(("candidate", settings.candidate))
            if settings.candidate_first:
                arms.reverse()
            for name, source in arms:
                arm = result["arms"][name] = {}
                run_arm(settings, source.resolve(), artifacts / name, arm)
        if not settings.baseline_only:
            before = result["arms"]["baseline"]["requests"]
            after = result["arms"]["candidate"]["requests"]
            result["output_ids_match"] = all(
                a["output_ids"] == b["output_ids"] for a, b in zip(before, after)
            )
            result["offload_counts_match"] = all(
                len(a["offload"]["submit_ns"]) == len(b["offload"]["submit_ns"])
                and a["offload"]["submitted_tokens"] == b["offload"]["submitted_tokens"]
                for a, b in zip(before, after)
            )
            if not result["output_ids_match"] or not result["offload_counts_match"]:
                raise RuntimeError(
                    "Baseline and candidate outputs or offload submissions differ"
                )
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        output.write_text(
            json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--decode-worker"]:
        run_decode_worker(sys.argv[2:])
    else:
        main()
