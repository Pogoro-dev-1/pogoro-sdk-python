"""Environment settings. Pogoro settings use the PGR_ prefix, the same names the
Pogoro CLI reads."""

from __future__ import annotations

import os
from typing import Mapping, Optional


def getenv(name: str, env: Optional[Mapping[str, str]] = None) -> str:
    """The value of PGR_<name>, else "". Blank values count as unset."""
    env = os.environ if env is None else env
    return (env.get("PGR_" + name) or "").strip()
