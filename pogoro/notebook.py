"""Jupyter and IPython: `%load_ext pogoro` adds two magics.

    %%pogoro --cpu 2 --packages numpy,pandas
    import numpy as np
    print(np.arange(6).sum())

runs the cell as a job, prints its output as it comes, and cancels the job if
the cell is interrupted. Options: `--gpu-enabled`, `--cpu N`, `--ram-mb N`,
`--packages a,b` (or `--packages auto`, for the packages the cell imports, at
the versions installed here), `--runtime NAME`, `--timeout SECONDS`.

    %pogoro_status JOB_ID

shows a job's status and cost. Both use the default client
(`pogoro.default_client()`). Nothing here imports IPython: the shell hands
itself to `load_ipython_extension`.
"""

from __future__ import annotations

import argparse
import html
import shlex
import sys
from typing import Any, Dict, List, Optional

__all__ = ["load_ipython_extension", "cell_magic", "status_magic", "job_html", "result_html"]


def load_ipython_extension(ipython: Any) -> None:
    """Called by `%load_ext pogoro`."""
    ipython.register_magic_function(cell_magic, magic_kind="cell", magic_name="pogoro")
    ipython.register_magic_function(status_magic, magic_kind="line", magic_name="pogoro_status")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="%%pogoro", add_help=False,
                                description="Run the cell as a Pogoro job and print its output.")
    p.add_argument("--gpu-enabled", action="store_true", help="a GPU when one fits, else CPUs with GPU code working")
    p.add_argument("--cpu", type=int, help="CPUs for the job")
    p.add_argument("--ram-mb", type=int, help="memory for the job, in MiB")
    p.add_argument("--packages", default="", help="packages to install, comma-separated, or auto")
    p.add_argument("--runtime", help="runtime (python, datascience, pytorch, ...)")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait before cancelling the job")
    return p


def _options(line: str) -> Optional[Dict[str, Any]]:
    parser = _parser()
    try:
        args = parser.parse_args(shlex.split(line))
    except SystemExit:  # argparse printed what was wrong
        parser.print_usage(sys.stderr)
        return None
    opts: Dict[str, Any] = {"timeout": args.timeout}
    if args.gpu_enabled:
        opts["gpu_enabled"] = True
    if args.cpu is not None:
        opts["cpu"] = args.cpu
    if args.ram_mb is not None:
        opts["ram_mb"] = args.ram_mb
    if args.runtime:
        opts["runtime"] = args.runtime
    if args.packages.strip() == "auto":
        opts["packages"] = "auto"
    elif args.packages.strip():
        packages: List[str] = [p.strip() for p in args.packages.split(",") if p.strip()]
        opts["packages"] = packages
    return opts


def cell_magic(line: str, cell: str) -> None:
    """`%%pogoro [options]`: run the cell as a job and print its output."""
    from . import default_client
    opts = _options(line)
    if opts is None:
        return
    result = default_client().invoke(["python", "-c", cell], sources={"cell.py": cell},
                                     on_log=lambda text: print(text, end="", flush=True), **opts)
    if not result.ok:
        job = result.job
        why = f"exit code {job.exit_code}" if job.exit_code is not None else (job.failure_reason or job.status)
        print(f"pogoro: job {job.id} {job.status} ({why})", file=sys.stderr)


def status_magic(line: str) -> Any:
    """`%pogoro_status JOB_ID`: the job, shown with its status and cost."""
    from . import default_client
    job_id = line.strip()
    if not job_id:
        print("usage: %pogoro_status JOB_ID", file=sys.stderr)
        return None
    return default_client().get(job_id)


# -- HTML for Job and Result (their _repr_html_) ---------------------------------

_COLORS = {"succeeded": "#1a7f37", "failed": "#cf222e", "lost": "#cf222e", "preempted": "#9a6700",
           "cancelled": "#6e7781", "running": "#0969da", "queued": "#6e7781", "waiting": "#6e7781"}
_OUTPUT_LINES = 20


def _status(status: str) -> str:
    color = _COLORS.get(status, "#6e7781")
    return f'<span style="color:{color};font-weight:600">{html.escape(status)}</span>'


def job_html(job: Any) -> str:
    """One line: id, status, exit code, size, cost and why it fell back to CPUs."""
    from .models import format_usd
    bits = [f"<code>{html.escape(job.id)}</code>", _status(job.status)]
    if job.exit_code is not None:
        bits.append(f"exit {int(job.exit_code)}")
    if job.job_class:
        bits.append(html.escape(job.job_class))
    elif job.cpu:
        bits.append(f"{int(job.cpu)} CPU, {int(job.ram_mb)} MiB")
    bits.append(format_usd(job.cost_micros))
    if job.failure_reason:
        bits.append(html.escape(job.failure_reason))
    if job.fallback:
        bits.append("on CPUs: " + html.escape(job.fallback))
    return '<div class="pogoro-job">pogoro job ' + " &middot; ".join(bits) + "</div>"


def result_html(result: Any) -> str:
    """The job's line and the last lines of its output."""
    lines = result.output.splitlines()
    tail = lines[-_OUTPUT_LINES:]
    note = ""
    if result.truncated or len(lines) > len(tail):
        note = f'<div style="color:#6e7781">last {len(tail)} lines</div>'
    out = ""
    if tail:
        out = note + '<pre style="max-height:20em;overflow:auto">' + html.escape("\n".join(tail)) + "</pre>"
    return job_html(result.job) + out
