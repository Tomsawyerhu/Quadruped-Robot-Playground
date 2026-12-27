"""Archive request bodies with content-addressed image blobs. Never save HTTP headers."""
from hashlib import sha256
import base64
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


def _require(value, message):
    if not value:
        raise ValueError(message)


def local_identity(folder, provider, model, steps, *, endpoint=None):
    """Bind a local transport record to this frozen deployment and this one task."""
    folder = Path(folder).resolve()
    if folder.parent.name == "episodes":
        root = folder.parents[1]
    else:
        _require(folder.parent.name.isdigit() and folder.parents[1].name == folder.name
                 and folder.parents[2].name == "archive", "wrong checkpoint directory")
        root = folder.parents[3]
    deployment = (root / "deployment.json").read_bytes()
    cfg = json.loads(deployment)
    url = urlsplit(cfg["base_url"])
    _require(provider in ("local_react", "local_codex") and cfg.get("verified_replay") is True
             and cfg["provider"] == provider and cfg["model"] == model and cfg["steps"] == steps
             and folder.name in cfg["ids"] and cfg.get("run", root.name) == root.name
             and url.scheme == "http" and url.hostname == "127.0.0.1" and url.port
             and url.username is None and url.password is None and not url.query and not url.fragment
             and url.path.rstrip("/") == "/v1" and (endpoint is None or cfg["base_url"] == endpoint),
             "different local deployment, endpoint, task or budget")
    # Use the run name, not the server mount point. A synced copy can be audited offline.
    stamp = sha256(root.name.encode() + b"\0" + folder.name.encode() + b"\0" + deployment).hexdigest()
    identity = dict(provider=provider, model=model, deployment_task_sha256=stamp)
    identity["step_cap" if provider == "local_codex" else "steps"] = steps
    return identity


def retryable_http_kind(status, obj):
    """Classify only transient HTTP errors which carry no model decision."""
    if status not in (408, 429) and not 500 <= status < 600:
        return None
    for data in (obj, obj.get("response"), obj.get("error")):
        if isinstance(data, dict) and (
            data.get("status") == "completed" or data.get("output") or data.get("choices")
            or data.get("tool_calls") or data.get("call_id") or data.get("type") == "function_call"
        ):
            return None
    if obj.get("type") == "stream.unparsed" and re.search(
        r'"(?:function_call|tool_calls|choices|call_id|output)"', obj.get("data", "")
    ):
        return None
    return "http_5xx" if status >= 500 else f"http_{status}"


_CLOCK = re.compile(r"Wall time: [0-9.]+ seconds\nOutput:\n?")
_CLI_DATE = re.compile(r"<current_date>\d{4}-\d{2}-\d{2}</current_date>")


def _normalize_cli_text(text):
    text = re.sub(r"/tmp/go2cx-[\w-]+", "/tmp/go2cx-RUN", text)
    return _CLI_DATE.sub("<current_date>DATE</current_date>", text)


def _encode(value, *, canonical=False):
    return json.dumps(value, ensure_ascii=False, sort_keys=canonical, separators=(",", ":"), allow_nan=False).encode()


def request_stamp(body):
    """Keep the wire hash and separately compare stable CLI content.

    The CLI generates a new scratch directory, cache/session identifiers,
    user/receipt IDs, calendar date and elapsed-time banners on every launch.
    Only remove these fields from comparison. Never alter the transmitted request.
    """
    stable = {k: v for k, v in body.items() if k not in ("client_metadata", "prompt_cache_key", "input")}
    digest = sha256(_encode(stable, canonical=True))
    for original in body["input"]:
        item = dict(original)
        if item.get("role") in ("developer", "user"):
            item.pop("id", None)
            item["content"] = [dict(p, text=_normalize_cli_text(p["text"]))
                               if p["type"] == "input_text" else p for p in item["content"]]
        if item["type"] == "function_call_output":
            item.pop("id", None)
            parts = item["output"]
            if isinstance(parts, list) and parts and _CLOCK.fullmatch(parts[0].get("text", "")):
                item["output"] = [dict(parts[0], text="Output:\n"), *parts[1:]]
        digest.update(_encode(item, canonical=True))
    payload = _encode(body)
    return dict(body_sha256=sha256(payload).hexdigest(), body_bytes=len(payload),
                content_sha256=digest.hexdigest(), items=len(body["input"]))


def record_input(folder, turn, payload, secret):
    """Save the exact JSON data structure, separating image bytes once per digest."""
    import gzip
    if secret and secret.encode("utf-8") in payload:
        raise ValueError("Credential in request body. Request was not sent.")
    root = Path(folder)
    images = root / "wire-images"
    images.mkdir(mode=0o700, exist_ok=True)

    def store(value):
        if isinstance(value, dict):
            return {k:store(v) for k,v in value.items()}
        if isinstance(value, list):
            return [store(v) for v in value]
        if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
            media, data = value.split(",", 1)
            binary = base64.b64decode(data, validate=True)
            key = sha256(binary).hexdigest()
            file = images / key
            if not file.exists():
                file.write_bytes(binary)
            return {"$go2_image": key, "prefix": media}
        return value

    row = dict(turn=turn, body_sha256=sha256(payload).hexdigest(),
               body=store(json.loads(payload)))
    with gzip.open(root / "requests.jsonl.gz", "ab", compresslevel=3) as stream:
        stream.write(_encode(row) + b"\n")


def read_input(folder, turn):
    """Read a recorded request. Refuse mismatched bytes or image references."""
    import gzip
    root = Path(folder)
    with gzip.open(root / "requests.jsonl.gz", "rb") as stream:
        row = next((r for r in map(json.loads, stream) if r["turn"] == turn), None)
    if not row:
        raise ValueError("No recorded input for this request.")

    def restore(value):
        if isinstance(value, dict):
            if set(value) == {"$go2_image", "prefix"}:
                key = value["$go2_image"]
                if not re.fullmatch("[a-f0-9]{64}", key):
                    raise ValueError("Invalid image reference")
                binary = (root / "wire-images" / key).read_bytes()
                if sha256(binary).hexdigest() != key:
                    raise ValueError("Recorded image was modified")
                return value["prefix"] + "," + base64.b64encode(binary).decode()
            return {k:restore(v) for k,v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    body = restore(row["body"])
    if sha256(_encode(body)).hexdigest() != row["body_sha256"]:
        raise ValueError("Recorded request was modified")
    return body


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export one recorded model input, including its embedded image data.")
    parser.add_argument("episode", type=Path)
    parser.add_argument("turn", type=int)
    args = parser.parse_args()
    print(_encode(read_input(args.episode, args.turn)).decode("utf-8"))
