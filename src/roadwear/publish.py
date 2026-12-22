"""Push a built artefact to a dashboard that hosts it.

    outputs/<client>/<file>.parquet  --POST-->  dashboard registry

The dashboard is an *artefact registry*, not a second pipeline: it stores what
this repo built, indexed by client and kind, and never recomputes any of it. So
the wire format is the file on disk, byte for byte, with its ``.provenance.json``
sidecar as the manifest. The sha256 in the manifest is checked on the far side,
which makes the chain raw -> tables -> model -> artefact -> dashboard verifiable
at every link rather than only at the ones inside this repo.

Four kinds, and what each one means to the receiver:

    segments      the asset register. Supersedes — replaces wholesale.
    inspections   the measurement record. Accumulates — upserted per reading.
    predictions   one model run. Versioned — previous runs are kept.
    benchmark     one comparison run's pair frame. Versioned.

``requests`` is deliberately not a dependency: this is one multipart POST and
the stdlib does it in thirty lines.
"""

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from roadwear.delivery import sha256

KINDS = ("segments", "inspections", "predictions", "benchmark")

# A province reference table with geometry is tens of MB and a predictions file
# with a dense curve per segment is larger. Neither is a streaming problem, but
# a dashboard behind a default proxy will refuse them silently, so the timeout
# is generous and the failure is named.
TIMEOUT_SECONDS = 600


def sidecar_path(artefact: Path) -> Path:
    """Where ``delivery.write_provenance`` puts the sidecar for ``artefact``."""
    return artefact.with_suffix(artefact.suffix + ".provenance.json")


def read_manifest(artefact: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """The artefact's sidecar plus its own sha256, as the manifest to send.

    A missing sidecar is an error rather than an empty manifest. Every write
    path in this repo produces one, so its absence means the file was produced
    by something that did not record where it came from — exactly the thing
    the registry exists to refuse.
    """
    side = sidecar_path(artefact)
    if not side.exists():
        raise FileNotFoundError(
            f"No provenance sidecar beside {artefact}. Expected {side.name} — "
            "rebuild the artefact with the script that writes one."
        )
    return {
        "sha256": sha256(artefact),
        "filename": artefact.name,
        "provenance": json.loads(side.read_text()),
        **(extra or {}),
    }


def _multipart(fields: dict[str, str], filename: str, payload: bytes) -> tuple[bytes, str]:
    """Encode one file plus some string fields as multipart/form-data."""
    boundary = uuid.uuid4().hex
    sep = f"--{boundary}".encode()
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    parts: list[bytes] = []
    for name, value in fields.items():
        parts += [
            sep,
            f'Content-Disposition: form-data; name="{name}"'.encode(),
            b"",
            str(value).encode(),
        ]
    parts += [
        sep,
        f'Content-Disposition: form-data; name="file"; filename="{filename}"'.encode(),
        f"Content-Type: {content_type}".encode(),
        b"",
        payload,
        f"--{boundary}--".encode(),
        b"",
    ]
    return b"\r\n".join(parts), f"multipart/form-data; boundary={boundary}"


def push(
    base_url: str,
    operator_key: str,
    source_id: str,
    kind: str,
    artefact: Path,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """POST one artefact to ``<base_url>/sources/<source_id>/artifacts/<kind>``.

    Returns the registry's row for what it stored: its artefact id, version and
    row count. Raises with the server's own message on anything but a 2xx —
    a rejected sha256 or an unknown client should stop a publish loop, not be
    printed and walked past.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}. Known: {', '.join(KINDS)}.")
    artefact = Path(artefact)
    if not artefact.exists():
        raise FileNotFoundError(artefact)

    manifest = manifest or read_manifest(artefact)
    body, content_type = _multipart(
        {"manifest": json.dumps(manifest)}, artefact.name, artefact.read_bytes()
    )
    url = f"{base_url.rstrip('/')}/sources/{source_id}/artifacts/{kind}"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": content_type, "X-Operator-Key": operator_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"{url} -> {exc.code}: {detail}") from exc


def remote_versions(
    base_url: str, operator_key: str, source_id: str
) -> dict[tuple[str, str], str]:
    """(kind, filename) -> sha256 of what the registry currently holds.

    What ``--skip-unchanged`` compares against. Keyed on the FILENAME and not
    on the kind alone: one client has a predictions file per damage kind, so
    "the newest predictions artefact" is whichever was pushed last and
    comparing against it re-uploads the other one every time.

    An unknown source is not an error: a client that has never been published
    simply holds nothing.
    """
    url = f"{base_url.rstrip('/')}/sources/{source_id}/artifacts"
    request = urllib.request.Request(url, headers={"X-Operator-Key": operator_key})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            rows = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    # Newest first from the server, so the first row for a file is current.
    out: dict[tuple[str, str], str] = {}
    for row in rows:
        out.setdefault((row["kind"], row["filename"]), row["sha256"])
    return out


__all__ = ["KINDS", "push", "read_manifest", "remote_versions", "sidecar_path"]
