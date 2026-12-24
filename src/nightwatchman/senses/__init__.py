"""Senses: one small detector per kind of event, discovered by everything else.

Importing this package registers the built-in senses. See ``base`` for the
contract and for how another package adds its own.
"""

from . import fall, flame, running, unusual  # noqa: F401  (importing registers them)
from .base import Sense, Signal, View, available, get, load_plugins, make_senses, register

# Senses from other installed packages. One that fails to import is named here
# and otherwise ignored; `nwm senses` shows it.
BROKEN_PLUGINS: list[str] = load_plugins()

__all__ = [
    "BROKEN_PLUGINS",
    "Sense",
    "Signal",
    "View",
    "available",
    "get",
    "load_plugins",
    "make_senses",
    "register",
]
