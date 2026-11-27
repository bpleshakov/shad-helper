"""Reuse definitive illustration replies for the exact serialized Responses request."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .jobs import fingerprint, read_json, sha256_file, write_json
from .openai_client import PlanClient
from .run_diagnostics import record_requests


def definitive_reply(reply, required=()):
    if not isinstance(reply, dict) or not set(required).issubset(reply):
        return False
    if any(reply.get(key) == "uncertain" for key in ("status", "verdict", "relation")):
        return False
    checks = reply.get("checks", {})
    return (isinstance(checks, dict) and "uncertain" not in checks.values()
            and all(definitive_reply(value) for key, value in reply.items() if key.startswith("SOURCE_")))


def _entry(job, digest):
    path = Path(job).resolve() / "checkpoints" / "illustration-replies" / (digest + ".json")
    if path.resolve() != path:
        raise ValueError("Illustration reply cache path must stay inside the job without symlinks")
    return path


def _save(path, digest, reply):
    record = {"response": reply, "fingerprint": fingerprint((digest, reply))}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False) as tmp:
        json.dump(record, tmp, ensure_ascii=False)
        tmp.close()
        Path(tmp.name).replace(path)


def checked_reply(job, client, folder, instructions, text, schema, images, validate):
    """Validate both live and saved replies against the caller's current inputs."""
    model = getattr(client, "model", None)
    payload = PlanClient.request_payload(model, instructions, text, schema, images=images)
    digest = hashlib.sha256(payload).hexdigest()
    path = _entry(job, digest)
    call = {"instructions": instructions, "text": text, "schema": schema, "model": model,
            "images": [{"label": label, "file": str(image.absolute().relative_to(
                folder.absolute(), walk_up=True)), "sha256": sha256_file(image)} for label, image in images],
            "request_sha256": digest}
    try:
        saved = read_json(path)
        reply = saved["response"]
        if (saved["fingerprint"] != fingerprint((digest, reply))
                or not definitive_reply(reply, schema["required"])):
            raise ValueError("Invalid cached illustration reply")
        validate(reply)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    else:
        write_json(folder / "call.json", dict(call, reused=True))
        write_json(folder / "response.json", reply)
        return reply
    write_json(folder / "call.json", call)
    if client is None:
        raise RuntimeError("Visual verification client is unavailable")
    with record_requests(client, folder):
        # Send the bytes already hashed. Injected clients can implement complete() themselves.
        if getattr(client.complete, "__func__", None) is PlanClient.complete:
            reply = client.complete_payload(payload)
        else:
            reply = client.complete(instructions, text, schema, images=images)
    write_json(folder / "response.json", reply)
    validate(reply)
    if definitive_reply(reply, schema["required"]):
        _save(path, digest, reply)
    return reply


def preserve_archived_replies(job, handoff):
    """Recover missing reply checkpoints from saved POSTs before clearing the handoff."""
    for area in ("requests", "verification", "figure-reconciliation"):
        for response in (handoff / area).rglob("response.json"):
            if area == "requests" and "cited-drawings" not in response.relative_to(handoff).parts:
                continue
            folder = response.parent
            try:
                call = read_json(folder / "call.json")
                if not call.get("images") or call.get("reused"):
                    continue
                reply = read_json(response)
                if not definitive_reply(reply, call["schema"]["required"]):
                    continue
                recorded = call.get("request_sha256")
                if recorded is not None and (not re.fullmatch(r"[0-9a-f]{64}", recorded)
                                              or _entry(job, recorded).is_file()):
                    continue
                last = max(folder.glob("http-*.request.json"), default=None)
                if last is None:
                    continue
                request = read_json(last)
                body = last.with_name(last.name.replace(".request.", ".body."))
                # An interrupted later attempt can leave an older response in the same folder.
                if (request.get("method") != "POST" or request.get("body") != body.name
                        or body.resolve() != body.absolute() or response.resolve() != response.absolute()
                        or max(last.stat().st_mtime_ns, body.stat().st_mtime_ns,
                               (folder / "call.json").stat().st_mtime_ns) > response.stat().st_mtime_ns):
                    continue
                digest = sha256_file(body)
                path = _entry(job, digest)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            if (recorded is None or recorded == digest) and not path.exists():
                _save(path, digest, reply)
