"""
One declaration of the server-key fallback rule.

Both entry points need it and both used to be able to disagree about it. The
HTTP layer parsed `ALLOW_SERVER_KEY_FALLBACK` itself and refused a keyless
request; the Celery task had no gate at all, so anything that could publish to
the broker started a spend against the worker's own `ANTHROPIC_API_KEY` without
ever meeting that refusal. Re-stating the parsing in a second place would only
move the problem, so the rule lives here and is read, not copied.

It is read fresh on each call rather than frozen at import, so a process can be
started with the flag off and a test can turn it on without reloading modules.
"""

from __future__ import annotations

import os

_TRUTHY = ("1", "true", "yes")


def allow_server_key_fallback() -> bool:
    """
    Whether a request with no caller-supplied key may fall back to the server's.

    Off unless explicitly opted in. The asymmetry is deliberate: a key is put in
    the environment to record a demo run, and if that environment is ever
    exposed, strangers spend the owner's money with no signal that it is
    happening. Opting in is a deliberate act; forgetting to opt out should not
    be.
    """
    return os.environ.get("ALLOW_SERVER_KEY_FALLBACK", "").strip().lower() in _TRUTHY
