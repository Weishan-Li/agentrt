"""Run the agent on the SWE-bench Lite mini set and judge it with the official harness.

    python -m evals.swebench.run            # solve and judge all tasks
    python -m evals.swebench.run --gold     # judge the reference patches, to check the setup

Every task starts from the repository in its official image. The agent sees only
the issue text; the hidden tests stay in the dataset and are applied by the harness.

No task starts while the model costs its peak price; the run waits and then goes on.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
from datetime import datetime
from pathlib import Path

from agentrt.cli import DEFAULT_PROMPT, _load_dotenv, run
from agentrt.context import ContextConfig
from agentrt.models import ModelConfig
from agentrt.observability import Pricing, pricing_for
from agentrt.sandbox import SandboxConfig

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
HARNESS_IMAGE = "agentrt-swebench:5.0.2"
TESTBED = "/testbed"  # the images install the package from this path
CONDA = "/opt/miniconda3"
COMMAND_TIMEOUT = 300.0  # test suites run many times slower on a mounted Windows folder
ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length=100"
)

TASK = """\
Fix the issue below in this repository. The project's Python environment is already set up; \
nothing can be installed. Your change will be checked by tests you cannot see.

<issue>
{issue}
</issue>"""


# --- dataset ------------------------------------------------------------------


def load_tasks(names: list[str] | None = None) -> tuple[dict, list[dict]]:
    """The mini set's definition and its dataset rows, which are downloaded once."""
    mini = json.loads((HERE / "mini.json").read_text(encoding="utf-8"))
    wanted = names or mini["tasks"]
    unknown = set(wanted) - set(mini["tasks"])
    if unknown:
        raise SystemExit(f"not in mini.json: {', '.join(sorted(unknown))}")
    cache = RUNS / "dataset.json"
    if not cache.is_file():
        RUNS.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(_download(mini["dataset"], mini["split"])), encoding="utf-8")
    rows = {row["instance_id"]: row for row in json.loads(cache.read_text(encoding="utf-8"))}
    return mini, [rows[name] for name in wanted]


def _download(dataset: str, split: str) -> list[dict]:
    rows: list[dict] = []
    while True:
        url = ROWS_URL.format(dataset=dataset.replace("/", "%2F"), split=split, offset=len(rows))
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        rows += [entry["row"] for entry in page["rows"]]
        if not page["rows"] or len(rows) >= page["num_rows_total"]:
            return rows


# --- repository ---------------------------------------------------------------


def docker(*args: str) -> bytes:
    done = subprocess.run(["docker", *args], capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def checkout(image: str, dest: Path) -> None:
    """Copy the repository out of the task's image."""
    container = docker("create", image).decode().strip()
    try:
        extract(docker("cp", f"{container}:{TESTBED}", "-"), dest)
    finally:
        docker("rm", "--force", container)


def extract(archive: bytes, dest: Path) -> None:
    """Unpack a tar of one directory into dest."""
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            _, _, member.name = member.name.partition("/")
            if not member.name:
                continue
            if member.issym() and os.name == "nt":
                # Creating links needs extra rights on Windows; do what git does there.
                target = dest / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(member.linkname.encode())
                continue
            tar.extract(member, dest, filter="tar")


def snapshot(repo: Path) -> str:
    """Store the working tree as a git tree object, without touching the repository's own index."""
    index = repo.parent / "snapshot.index"
    shutil.copyfile(repo / ".git" / "index", index)
    git(repo, "add", "--all", index=index)
    return git(repo, "write-tree", index=index).decode().strip()


def git(repo: Path, *args: str, index: Path | None = None) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    # The user's own settings, such as autocrlf, would change the patch.
    env |= {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    settings = ["-c", "core.longpaths=true"]
    if os.name == "nt":
        settings += ["-c", "core.fileMode=false", "-c", "core.symlinks=false"]
    done = subprocess.run(["git", *settings, *args], cwd=repo, env=env, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def make_patch(repo: Path, before: str) -> str:
    """Everything the agent changed since the snapshot, new files included."""
    return git(repo, "diff", "--binary", "--no-color", before, snapshot(repo)).decode("utf-8", errors="replace")


def remove_tree(path: Path) -> None:
    def retry(function, name, _exc):
        os.chmod(name, stat.S_IWRITE)  # git's object files are read-only
        function(name)

    shutil.rmtree(path, onexc=retry)


# --- solve and judge ------------------------------------------------------------


async def wait_for_offpeak(
    pricing: Pricing | None, name: str, now=lambda: datetime.now().astimezone(), sleep=asyncio.sleep
) -> None:
    announced = False
    while pricing is not None and (end := pricing.peak_ends(now())):
        if not announced:
            print(f"[{name}] waiting for off-peak prices at {end:%H:%M} Beijing time; --allow-peak starts now", flush=True)
            announced = True
        # Short sleeps: a long one would run late if the computer is suspended meanwhile.
        await sleep(min(60.0, (end - now()).total_seconds()))


async def solve(task: dict, folder: Path, max_steps: int, keep_repo: bool, context: ContextConfig | None) -> dict:
    """Run the agent on one task. A crash is recorded as a failed task, not raised."""
    name = task["instance_id"]
    folder.mkdir(parents=True)
    repo = folder / "repo"
    record: dict = {"task": name, "status": "error", "patch": ""}
    start = time.perf_counter()
    with (folder / "agent.log").open("w", encoding="utf-8", buffering=1) as log:
        try:
            await asyncio.to_thread(checkout, task["image"], repo)
            before = await asyncio.to_thread(snapshot, repo)
            start = time.perf_counter()
            result = await run(
                repo,
                TASK.format(issue=task["problem_statement"]),
                DEFAULT_PROMPT.read_text(encoding="utf-8"),
                max_steps,
                trace_file=folder / "tools.jsonl",
                sandbox=SandboxConfig(
                    image=task["image"],
                    mount=TESTBED,
                    env={"PATH": f"{CONDA}/envs/testbed/bin:{CONDA}/bin:/usr/local/bin:/usr/bin:/bin"},
                ),
                log=lambda text: print(text, file=log),
                command_timeout=COMMAND_TIMEOUT,
                context=context,
            )
            usage = result.usage
            record |= {
                "status": str(result.status),
                "steps": result.steps,
                "model_calls": usage.calls,
                "input_tokens": usage.input_tokens,
                "cache_hit_rate": round(usage.cache_hit_rate, 3),
                "output_tokens": usage.output_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
                "cost": None if usage.cost is None else round(usage.cost, 4),
                "currency": result.pricing.currency if result.pricing else None,
                "largest_prompt": result.largest_prompt,
                "context_shrinks": len(result.context_shrinks),
                "fingerprints": result.fingerprints,
                "tool_calls": len(result.tool_traces),
                "tool_failures": sum(t.status != "success" for t in result.tool_traces),
            }
            record["patch"] = await asyncio.to_thread(make_patch, repo, before)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc(file=log)
    record["seconds"] = round(time.perf_counter() - start, 1)
    (folder / "patch.diff").write_text(record["patch"], encoding="utf-8", newline="\n")
    if not keep_repo and repo.exists():
        await asyncio.to_thread(remove_tree, repo)
    print(f"[{name}] {record['status']} after {record['seconds']:.0f}s" + (f": {record['error']}" if "error" in record else ""))
    return record


def judge(mini: dict, names: list[str], folder: Path, run_id: str, workers: int, predictions: list[dict] | None) -> dict:
    """Run the official harness; predictions=None judges the reference patches."""
    source = "gold"
    if predictions is not None:
        lines = [json.dumps(prediction) for prediction in predictions]
        (folder / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        source = "predictions.jsonl"
    subprocess.run(["docker", "build", "-q", "-t", HARNESS_IMAGE, "-"], stdin=(HERE / "Dockerfile").open("rb"),
                   stdout=subprocess.DEVNULL, check=True)
    with (folder / "harness.log").open("wb") as log:
        code = subprocess.run(
            [
                "docker", "run", "--rm",
                # The harness starts one container per task next to its own.
                "--volume", "/var/run/docker.sock:/var/run/docker.sock",
                "--volume", f"{folder}:/out",
                "--volume", "agentrt-swebench-cache:/root/.cache",
                HARNESS_IMAGE,
                "--dataset_name", mini["dataset"], "--split", mini["split"],
                "--predictions_path", source, "--run_id", run_id,
                "--max_workers", str(workers), "--instance_ids", *names,
            ],
            stdout=log, stderr=subprocess.STDOUT,
        ).returncode
    reports = list(folder.glob(f"*.{run_id}.json"))
    if code != 0 or len(reports) != 1:
        raise SystemExit(f"the harness failed with exit code {code}, see {folder / 'harness.log'}")
    return json.loads(reports[0].read_text(encoding="utf-8"))


def format_table(records: list[dict]) -> str:
    """Markdown table with one row per task and a total."""
    lines = [
        "| Task | Resolved | Status | Steps | Input tokens (cached) | Output tokens | Cost | Time |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        lines.append(
            f"| {r['task']} | {'yes' if r['resolved'] else 'no'} | {r['status']} | {r.get('steps', '-')} "
            f"| {r.get('input_tokens', 0):,} ({r.get('cache_hit_rate', 0):.0%}) | {r.get('output_tokens', 0):,} "
            f"| {_cost([r])} | {r['seconds']:.0f}s |"
        )
    lines.append(
        f"| **Total** | **{sum(r['resolved'] for r in records)}/{len(records)}** | | {sum(r.get('steps', 0) for r in records)} "
        f"| {sum(r.get('input_tokens', 0) for r in records):,} | {sum(r.get('output_tokens', 0) for r in records):,} "
        f"| {_cost(records)} | |"
    )
    return "\n".join(lines)


def _cost(records: list[dict]) -> str:
    known = [r for r in records if r.get("cost") is not None]
    if not known:
        return "unknown"
    text = f"{sum(r['cost'] for r in known):.4f} {known[0]['currency']}"
    return text if len(known) == len(records) else f"at least {text}"


async def solve_all(
    tasks: list[dict], folder: Path, max_steps: int, concurrency: int, keep_repo: bool, wait_pricing: Pricing | None,
    context: ContextConfig | None,
) -> list[dict]:
    """Solve the tasks; with wait_pricing, start none of them during its peak hours."""
    slots = asyncio.Semaphore(concurrency)

    async def one(task: dict) -> dict:
        async with slots:
            await wait_for_offpeak(wait_pricing, task["instance_id"])
            return await solve(task, folder / task["instance_id"], max_steps, keep_repo, context)

    return list(await asyncio.gather(*(one(task) for task in tasks)))


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.swebench.run")
    parser.add_argument("--gold", action="store_true", help="judge the reference patches instead of the agent")
    parser.add_argument("--tasks", nargs="+", metavar="ID", help="only these tasks of the mini set")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--context-tokens", type=int, default=ContextConfig.max_tokens, help="0 turns the budget off")
    parser.add_argument("--concurrency", type=int, default=3, help="tasks to run at the same time")
    parser.add_argument("--keep-repos", action="store_true", help="keep the repositories the agent worked in")
    parser.add_argument("--allow-peak", action="store_true", help="start tasks at peak prices instead of waiting")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _load_dotenv(Path.cwd() / ".env")
    context = ContextConfig(args.context_tokens) if args.context_tokens else None
    mini, tasks = load_tasks(args.tasks)
    names = [task["instance_id"] for task in tasks]
    config = None if args.gold else ModelConfig.from_env()
    model = config.model if config else "gold"
    label = model.replace("/", "_") + (f"-thinking-{config.thinking}" if config and config.thinking else "")
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}"
    folder = RUNS / f"{run_id}-{label}"
    folder.mkdir(parents=True)
    print(f"{len(tasks)} tasks, {label}, logs in {folder}")

    if args.gold:
        resolved = set(judge(mini, names, folder, run_id, args.concurrency, None)["resolved_ids"])
        for name in names:
            print(f"{name}: {'resolved' if name in resolved else 'NOT resolved'}")
        return 0 if resolved == set(names) else 1

    wait_pricing = None if args.allow_peak else pricing_for(config.model)
    records = asyncio.run(
        solve_all(tasks, folder, args.max_steps, args.concurrency, args.keep_repos, wait_pricing, context)
    )
    fingerprints = {f for r in records for f in r.get("fingerprints", [])}
    if len(fingerprints) > 1:
        print(f"warning: the model's backend changed during the run: {', '.join(sorted(fingerprints))}")
    # Saved before judging, so a harness failure does not lose the paid part.
    _save(folder, config, args.max_steps, context, mini, records)
    predictions = [
        {"instance_id": r["task"], "model_name_or_path": f"agentrt-{model}", "model_patch": r["patch"]} for r in records
    ]
    report = judge(mini, names, folder, run_id, args.concurrency, predictions)
    for record in records:
        record["resolved"] = record["task"] in report["resolved_ids"]
        if record["task"] in report.get("error_ids", []):
            record["judge_error"] = True
    _save(folder, config, args.max_steps, context, mini, records)
    print("\n" + format_table(records))
    return 0


def _save(
    folder: Path, config: ModelConfig, max_steps: int, context: ContextConfig | None, mini: dict, records: list[dict]
) -> None:
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=HERE, capture_output=True, text=True
    ).stdout.strip()
    summary = {
        "date": f"{datetime.now():%Y-%m-%d}", "commit": commit, "model": config.model,
        "thinking": config.thinking or "provider default", "temperature": config.temperature,
        "max_steps": max_steps, "context_tokens": context.max_tokens if context else None,
        "dataset": mini["dataset"], "results": records,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (folder / "summary.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
