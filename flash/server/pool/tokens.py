"""Credentials the plane mints for pool workers and their sessions, derived and never stored.

Both sides compute ``HMAC-SHA256(FREESOLO_INTERNAL_KEY, json.dumps([label, ...]))`` (the default
``json.dumps`` spelling, as the managed custom-session tokens do), so a worker verifies a session
token without asking the plane, and the token survives a migration to another worker: it binds
the session and its org, not the machine.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os

SESSION_LABEL = "flash-pool-session-v1"
ADMIN_LABEL = "flash-pool-admin-v1"
WORKER_TLS_LABEL = "flash-pool-worker-tls-v1"
WORKER_TLS_NAME = "flash-pool-worker"


def _secret() -> bytes:
    secret = os.environ.get("FREESOLO_INTERNAL_KEY", "")
    if not secret:
        raise RuntimeError("Flash Pool requires FREESOLO_INTERNAL_KEY on the control plane")
    return secret.encode()


def _mac(*parts: str):
    return hmac.new(_secret(), json.dumps(list(parts)).encode(), hashlib.sha256)


def session_token(session_id: str, org_id: str) -> str:
    return _mac(SESSION_LABEL, session_id, org_id).hexdigest()


def admin_token(worker_id: str) -> str:
    return _mac(ADMIN_LABEL, worker_id).hexdigest()


def worker_tls(worker_id: str) -> dict[str, str]:
    """A deterministic self-signed TLS identity for one worker: ``{"cert", "key"}`` (PEM).

    Like the custom-session identity: derived, so the plane can hand clients the certificate to
    pin without storing it, and it names no address (the VM's IP is unknown at launch). Clients
    trust exactly this certificate and skip hostname checks.
    """
    import datetime as dt

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.x509.oid import NameOID

    seed = _mac(WORKER_TLS_LABEL, worker_id).digest()
    key = Ed25519PrivateKey.from_private_bytes(seed)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, WORKER_TLS_NAME)])
    serial = int.from_bytes(hashlib.sha256(seed).digest()[:16], "big") >> 1 or 1
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(serial)
        .not_valid_before(dt.datetime(2026, 1, 1, tzinfo=dt.UTC))
        .not_valid_after(dt.datetime(2036, 1, 1, tzinfo=dt.UTC))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(WORKER_TLS_NAME)]), critical=False)
        .sign(key, None)
    )
    return {
        "cert": certificate.public_bytes(serialization.Encoding.PEM).decode(),
        "key": key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    }
