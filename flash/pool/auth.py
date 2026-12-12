"""Pool bearer tokens: HMAC-SHA256 over a JSON label tuple, keyed by FREESOLO_INTERNAL_KEY.

* session token: ``hmac(key, json(["flash-pool-session-v1", session_id, org_id])).hexdigest()``
* admin token:   ``hmac(key, json(["flash-pool-admin-v1", worker_id])).hexdigest()``

The control plane mints both from the same key, so nothing is stored or exchanged with the
worker beyond the key itself.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os

SESSION_LABEL = "flash-pool-session-v1"
ADMIN_LABEL = "flash-pool-admin-v1"


def _key(key=None):
    key = key if key is not None else os.environ.get("FREESOLO_INTERNAL_KEY", "")
    if not key:
        raise RuntimeError("flash pool tokens require FREESOLO_INTERNAL_KEY")
    return key.encode()


def _token(parts, key=None):
    return hmac.new(_key(key), json.dumps(parts).encode(), hashlib.sha256).hexdigest()


def session_token(session_id, org_id, *, key=None):
    return _token([SESSION_LABEL, session_id, org_id], key)


def admin_token(worker_id, *, key=None):
    return _token([ADMIN_LABEL, worker_id], key)


def bearer(header):
    """The token in an ``Authorization: Bearer <token>`` header, or ''."""
    if not isinstance(header, str) or not header.startswith("Bearer "):
        return ""
    return header[len("Bearer ") :].strip()


def matches(supplied, expected):
    return bool(supplied) and hmac.compare_digest(supplied.encode(), expected.encode())
