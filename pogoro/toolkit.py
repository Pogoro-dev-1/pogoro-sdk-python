"""Helpers for marketplace tools written in Python.

`pgr <publisher.tool>` runs an installed tool with its context in the
environment. These helpers read it; they mirror the helper `tool init
--template python` vendors, so a tool can use either.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional

from . import _env
from .client import Client

__all__ = ["token", "context", "permissions", "client"]


def token(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """This run's Pogoro token, or None when the tool has no Pogoro permission."""
    env = os.environ if env is None else env
    return _env.getenv("TOOL_TOKEN", env) or None


def permissions(env: Optional[Mapping[str, str]] = None) -> List[str]:
    """The permissions the user consented to at install time."""
    env = os.environ if env is None else env
    return [p for p in _env.getenv("TOOL_PERMISSIONS", env).split(",") if p]


def context(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Name, version, install dir, server URL and permissions of the running tool."""
    env = os.environ if env is None else env
    return {
        "name": _env.getenv("TOOL_NAME", env),
        "version": _env.getenv("TOOL_VERSION", env),
        "dir": _env.getenv("TOOL_DIR", env),
        "server": _env.getenv("SERVER", env),
        "permissions": permissions(env),
    }


def client(env: Optional[Mapping[str, str]] = None, **kwargs: Any) -> Client:
    """A Client for the tool's server and token. It raises when the tool was not
    granted a Pogoro permission, since then there is no token to use."""
    env = os.environ if env is None else env
    tok, server = token(env), _env.getenv("SERVER", env)
    if not tok or not server:
        raise RuntimeError("this tool has no Pogoro token: add jobs:write to its manifest permissions "
                           "and reinstall with --accept-permissions")
    # The token is sent to this server, so plain http is refused (except to
    # a loopback address) unless the caller passes allow_insecure=True.
    return Client(server, tok, **kwargs)
