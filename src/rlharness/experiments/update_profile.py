"""Checkpoint-based update profiling; never collects data or writes training checkpoints."""
from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import queue
import shutil
import tempfile
import time
import traceback
import uuid
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from ..utils.provenance import file_sha256, utc_now

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MATRIX = ROOT / "outputs/experiments/double_pendulum_prior_beta_300k_v1"


def read(path):
    return json.loads(path.read_text())


def live_children(matrix):
    """Avoid benchmarking beside active training or trusting a recycled PID."""
    live = []
    for rec in read(matrix / "manifest.json")["runs"]:
        pid = rec.get("pid")
        if not pid:
            continue
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if rec["run_key"] in command and "train.py" in command:
            live.append(pid)
    return live


def choose_checkpoint(matrix):
    candidates = []
    for rec in read(matrix / "manifest.json")["runs"]:
        axes = rec.get("axes", {})
        if axes.get("prior") != "ppo" or axes.get("source.beta") != .5 or rec["seed"] != 0:
            continue
        for run in (matrix / "runs").glob(rec["run_key"] + "__*"):
            path = run / "checkpoints/last.pt"
            if path.is_file():
                candidates.append(path)
    if not candidates:
        raise ValueError("No PPO beta=0.5 seed0 last checkpoint; pass --checkpoint explicitly")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def snapshot_checkpoint(checkpoint, target):
    """Verify copied model AND replay against the same sidecar before any worker loads them."""
    meta_file = checkpoint.with_suffix(".json")
    metadata_bytes = meta_file.read_bytes()
    meta = json.loads(metadata_bytes)
    replay = meta.get("replay")
    if not replay:
        raise ValueError("Use last.pt with its saved replay, not best.pt or final.pt")
    relative = Path(replay["file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid replay path in checkpoint sidecar")
    target.mkdir(parents=True, exist_ok=True)
    copied = target / checkpoint.name
    shutil.copyfile(checkpoint, copied)
    copied.with_suffix(".json").write_bytes(metadata_bytes)
    replay_copy = target / relative
    replay_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint.parent / relative, replay_copy)
    if (file_sha256(copied) != meta["sha256"] or file_sha256(replay_copy) != replay["sha256"]
            or meta_file.read_bytes() != metadata_bytes):
        raise ValueError("Checkpoint/replay changed or checksum mismatch; pause training and retry")
    return copied, replay_copy, meta


def _instrument(runner):
    import torch

    from ..algorithms import objectives, prior_flame

    def labelled(fn, name):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            with torch.profiler.record_function("PGOFP/" + name):
                return fn(*args, **kwargs)
        return call

    stack = ExitStack()
    for owner, name, label in (
        (prior_flame, "soft_critic_loss", "critic_forward_density_diagnostics"),
        (prior_flame, "actor_loss_reverse", "actor_candidates_jvp_diagnostics"),
        (prior_flame, "actor_loss_endpoint_is", "actor_endpoint"),
        (objectives, "meanflow_target", "meanflow_jvp"),
        (objectives, "_metrics", "actor_diagnostics"),
        (runner.agent.estimator, "estimate_at", "density_proxy"),
        (runner.agent.opt_actor, "step", "actor_optimizer"),
        (runner.agent.opt_critic, "step", "critic_optimizer"),
    ):
        stack.enter_context(patch.object(owner, name, labelled(getattr(owner, name), label)))
    return stack


def _worker(checkpoint, replay, output, device, steps, warmup, barrier, messages, worker, trace):
    import torch

    from ..algorithms.base import UpdateContext
    from ..training.runner import Runner

    output = Path(output)
    runner = None
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        overrides = [f"device={device}"] if device else []
        runner = Runner.from_checkpoint(checkpoint, overrides, run_dir=output / "scratch")
        if runner.cfg.algorithm.name not in ("prior_flame_m", "gaussian_flame_m"):
            raise ValueError("This profiler supports only prior_flame_m / gaussian_flame_m")
        runner.replay.load(replay)
        # The model/RNG were loaded, but no Runner.train(), collector.step(), save or Logger is invoked.
        spec = runner.source_sched.spec_at(None)
        if spec is None:
            spec = runner.source_sched.spec_at(runner.env_transitions)

        def synchronize():
            if runner.device.type == "cuda":
                torch.cuda.synchronize(runner.device)

        def update(label=False):
            ctx = torch.profiler.record_function("PGOFP/replay_and_normalizer") if label else ExitStack()
            with ctx:
                batch = runner.replay.sample(runner.cfg.train.batch_size, runner.rng.numpy("replay"), runner.device)
                norm = runner.norm.snapshot(runner.device)
            uctx = UpdateContext(spec, norm, runner.rng, runner.env_transitions,
                                 do_actor=runner.update_sched.do_actor(), log_step=False)
            ctx = torch.profiler.record_function("PGOFP/agent_update") if label else ExitStack()
            with ctx:
                runner.agent.update(batch, uctx)
                runner.update_sched.tick()

        for _ in range(warmup):
            update()
        synchronize()
        messages.put({"kind": "ready", "worker": worker, "pid": os.getpid()})
        barrier.wait(timeout=180)
        if runner.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runner.device)
        start = time.perf_counter()
        for _ in range(steps):
            update()
        synchronize()
        finish = time.perf_counter()
        result = {"worker": worker, "pid": os.getpid(), "steps": steps, "start": start, "finish": finish,
                  "elapsed_seconds": finish - start, "updates_per_second": steps / (finish - start),
                  "device": str(runner.device), "batch_size": runner.cfg.train.batch_size,
                  "checkpoint_env_step": runner.env_transitions, "beta": spec.beta,
                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(runner.device)
                  if runner.device.type == "cuda" else None}
        if trace:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if runner.device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with _instrument(runner), torch.profiler.profile(activities=activities, record_shapes=True,
                                                            profile_memory=True) as prof:
                for _ in range(trace):
                    update(label=True)
                    prof.step()
                synchronize()
            prof.export_chrome_trace(str(output / "trace.json"))
            operators = [{"name": event.key, "calls": event.count, "cpu_total_us": event.cpu_time_total,
                          "cpu_self_us": event.self_cpu_time_total,
                          "device_total_us": event.device_time_total,
                          "device_self_us": event.self_device_time_total}
                         for event in prof.key_averages()]
            (output / "operators.json").write_text(json.dumps(operators, indent=2))
            result["trace"] = str(output / "trace.json")
            result["cuda_operator_events_present"] = any(o["device_self_us"] > 0 for o in operators)
            (output / "operators_cpu.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
            if runner.device.type == "cuda":
                (output / "operators_cuda.txt").write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=40))
        (output / "result.json").write_text(json.dumps(result, indent=2))
        messages.put({"kind": "result", "worker": worker, "result": result})
    except BaseException:
        text = traceback.format_exc()
        secret = os.environ.get("WANDB_API_KEY")
        text = text.replace(secret, "[REDACTED]") if secret else text
        (output / "error.txt").write_text(text)
        messages.put({"kind": "error", "worker": worker, "error": text})
        raise
    finally:
        if runner is not None:
            runner.pool.close()
            runner.eval_pool.close()


def run_workers(checkpoint, replay, output, concurrency, steps, warmup, device, trace=0):
    ctx = mp.get_context("spawn")
    barrier, messages = ctx.Barrier(concurrency), ctx.Queue()
    processes, results = [], []
    try:
        for index in range(concurrency):
            worker_dir = output / f"worker{index}"
            worker_dir.mkdir(parents=True)
            proc = ctx.Process(target=_worker, args=(str(checkpoint), str(replay), str(worker_dir), device,
                                                     steps, warmup, barrier, messages, index, trace))
            proc.start()
            processes.append(proc)
        deadline = time.monotonic() + 600
        while len(results) < concurrency:
            if time.monotonic() > deadline:
                raise TimeoutError("Profile workers exceeded 10 minutes; see worker output")
            try:
                message = messages.get(timeout=.5)
            except queue.Empty:
                if any(p.exitcode is not None and p.exitcode != 0 for p in processes):
                    raise RuntimeError(f"Worker failed; see {output}/worker*/error.txt")
                continue
            print(f"[{output.name}] worker{message['worker']} {message['kind']}", flush=True)
            if message["kind"] == "error":
                raise RuntimeError(message["error"])
            if message["kind"] == "result":
                results.append(message["result"])
        elapsed = max(r["finish"] for r in results) - min(r["start"] for r in results)
        return {"concurrency": concurrency, "steps_per_worker": steps, "workers": results,
                "group_wall_seconds": elapsed, "total_updates_per_second": concurrency * steps / elapsed}
    finally:
        for proc in processes:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        messages.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to this matrix's PPO beta=.5 seed0 last.pt")
    parser.add_argument("--device", default=None, help="Defaults to the checkpoint's device; cross-device RNG restore may fail")
    parser.add_argument("--concurrency", default="1,2,3")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trace-steps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    counts = [int(c) for c in args.concurrency.split(",")]
    if (not counts or len(set(counts)) != len(counts) or any(c < 1 for c in counts)
            or args.steps < 1 or args.warmup < 0 or args.trace_steps < 0):
        parser.error("Concurrency must be distinct positive counts; steps positive; warmup/trace-steps nonnegative")
    if (args.matrix / "manifest.json").is_file():
        from .benchmark_suite import suite_lock

        # Hold the launcher's own lock so it cannot start jobs between the PID check and profiling.
        with suite_lock(args.matrix):
            active = live_children(args.matrix)
            if active:
                parser.error(f"Training still active (PIDs {active}); pause the launcher before profiling")
            return _run_profile(args, parser, counts)
    return _run_profile(args, parser, counts)


def _run_profile(args, parser, counts):
    checkpoint = (args.checkpoint or choose_checkpoint(args.matrix)).resolve()
    output = (args.output or ROOT / "outputs/profiling" / f"update_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}").resolve()
    source_run = checkpoint.parent.parent
    if output == source_run or output.is_relative_to(source_run):
        parser.error("Profile output must be outside the source training run directory")
    output.mkdir(parents=True, exist_ok=False)
    report = {"created_utc": utc_now(), "checkpoint": str(checkpoint), "formal_training": False,
              "warmup_updates": args.warmup, "benchmarks": [], "trace": None,
              "notes": ["Frozen replay update-only benchmark; no collection, evaluation or checkpoint writes.",
                        "Each worker reloads identical model/optimizer/RNG/replay; updates remain in memory only.",
                        "Periodic log_step diagnostics are excluded; per-update diagnostic scalars remain enabled.",
                        "Throughput is measured without profiler; the trace is a separate one-worker run."]}
    try:
        with tempfile.TemporaryDirectory(prefix="inputs_", dir=output) as temporary:
            copied, replay, meta = snapshot_checkpoint(checkpoint, Path(temporary) / "checkpoints")
            report["input_checksums"] = meta
            for concurrency in counts:
                print(f"[benchmark] concurrency={concurrency}, {args.steps} updates/worker", flush=True)
                group = run_workers(copied, replay, output / f"parallel{concurrency}", concurrency,
                                    args.steps, args.warmup, args.device)
                report["benchmarks"].append(group)
                print(f"[benchmark] total={group['total_updates_per_second']:.2f} updates/s", flush=True)
                (output / "summary.json").write_text(json.dumps(report, indent=2))
            if args.trace_steps:
                report["trace"] = run_workers(copied, replay, output / "trace", 1, 1,
                                              args.warmup, args.device, trace=args.trace_steps)
                traced = report["trace"]["workers"][0]
                if traced["device"].startswith("cuda") and not traced["cuda_operator_events_present"]:
                    report["notes"].append("CUDA kernel events were not captured; zero device time is not zero GPU work.")
                    print("[trace warning] 未采集到CUDA内核事件；不能把device_time=0解释为GPU没有计算。", flush=True)
                print(f"CPU operator table: {output / 'trace/worker0/operators_cpu.txt'}", flush=True)
        report["fastest_measured_concurrency"] = max(report["benchmarks"], key=lambda g: g["total_updates_per_second"])["concurrency"]
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2))
        print(f"Profile summary: {output / 'summary.json'}", flush=True)
    print("Fastest update-only concurrency:", report["fastest_measured_concurrency"])
    return 0
