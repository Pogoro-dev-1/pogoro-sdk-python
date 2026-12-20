"""How many of a batch of jobs have finished, for run_many and run_each.

A tqdm bar when tqdm is installed (its notebook bar in Jupyter, through
tqdm.auto), else one line on stderr that is rewritten in place. Shown by
default in Jupyter only.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

from .models import format_usd


def in_notebook() -> bool:
    """True when running in a Jupyter kernel (or Colab, which is one)."""
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    try:
        shell = ipython.get_ipython()
    except Exception:  # noqa: BLE001 - an odd IPython is not a notebook
        return False
    return shell is not None and any(c.__name__ == "ZMQInteractiveShell" for c in type(shell).__mro__)


class Progress:
    """Counts finished jobs, failures and cost; `update(outcome)` per job."""

    def __init__(self, total: int, enabled: Optional[bool] = None, *, stream: Any = None):
        self.total = total
        self.done = 0
        self.failed = 0
        self.cost_micros = 0
        self.enabled = in_notebook() if enabled is None else bool(enabled)
        self._stream = stream
        self._bar: Any = None
        self._width = 0
        if not self.enabled:
            return
        if stream is None:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                pass
            else:
                self._bar = tqdm(total=total, unit="job", desc="pogoro")
                return
        self._write()

    def update(self, outcome: Any) -> None:
        self.done += 1
        if isinstance(outcome, BaseException) or not getattr(outcome, "ok", True):
            self.failed += 1
        self.cost_micros += int(getattr(outcome, "cost_micros", 0) or 0)
        if not self.enabled:
            return
        if self._bar is not None:
            self._bar.set_postfix_str(self._extra(), refresh=False)
            self._bar.update(1)
        else:
            self._write()

    def close(self) -> None:
        if not self.enabled:
            return
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        else:
            out = self._stream or sys.stderr
            out.write("\n")
            out.flush()
        self.enabled = False

    def _extra(self) -> str:
        parts = [f"{self.failed} failed"] if self.failed else []
        return ", ".join(parts + [format_usd(self.cost_micros)])

    def _write(self) -> None:
        line = f"pogoro: {self.done}/{self.total} jobs done, {self._extra()}"
        out = self._stream or sys.stderr
        out.write("\r" + line + " " * max(0, self._width - len(line)))
        out.flush()
        self._width = len(line)
