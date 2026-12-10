"""LLM client: pluggable provider + on-disk cache that doubles as the call log.

Every call is stored as results/cache/<key[:2]>/<key>.json with the full
request (system + user prompt), the response text, token usage and latency.
The key is a SHA-256 of the request, which includes a per-call seed, so
re-running a run replays it exactly and different seeds never share a reply.

Providers:
  anthropic  Anthropic Messages API (needs ANTHROPIC_API_KEY)
  openai     any OpenAI-compatible /chat/completions server: vLLM, Ollama,
             hosted APIs. Uses only the standard library.
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def call_key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def seed_int(*parts):
    """Deterministic 31-bit seed from any parts (used for per-call sampling seeds)."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class LLM:
    def __init__(self, provider, model, cache_dir="results/cache", temperature=1.0,
                 max_tokens=1024, extra_body=None, base_url=None, api_key_env=None,
                 call_fn=None):
        self.model = model
        self.provider = provider
        self.params = {"temperature": temperature, "max_tokens": max_tokens,
                       "extra_body": extra_body or {}}
        self.cache_dir = Path(cache_dir)
        self._call = call_fn or make_provider(provider, base_url, api_key_env)

    def complete(self, system, user, call_seed):
        request = {"provider": self.provider, "model": self.model, "system": system,
                   "user": user, "seed": call_seed, **self.params}
        key = call_key(request)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            return {**rec, "cached": True}
        t0 = time.time()
        text, usage = self._call(request)
        rec = {"key": key, "request": request, "response": text, "usage": usage,
               "latency_s": time.time() - t0,
               "time": datetime.now(timezone.utc).isoformat()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(path)
        return {**rec, "cached": False}


def make_provider(provider, base_url=None, api_key_env=None):
    if provider == "anthropic":
        return _anthropic()
    if provider == "openai":
        return _openai_compatible(base_url, api_key_env)
    raise ValueError(f"unknown provider {provider!r}")


def _anthropic():
    import anthropic
    client = anthropic.Anthropic(max_retries=8)

    def call(req):
        kwargs = dict(model=req["model"], system=req["system"], max_tokens=req["max_tokens"],
                      messages=[{"role": "user", "content": req["user"]}], **req["extra_body"])
        if req["temperature"] is not None:
            kwargs["temperature"] = req["temperature"]
        msg = client.messages.create(**kwargs)
        text = "".join(b.text for b in msg.content if b.type == "text")
        return text, {"input_tokens": msg.usage.input_tokens,
                      "output_tokens": msg.usage.output_tokens}
    return call


def _openai_compatible(base_url, api_key_env=None, retries=8):
    if not base_url:
        raise ValueError("openai provider needs base_url, e.g. http://localhost:8000/v1")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key_env and os.environ.get(api_key_env):
        headers["Authorization"] = f"Bearer {os.environ[api_key_env]}"

    def call(req):
        body = {"model": req["model"], "max_tokens": req["max_tokens"], "seed": req["seed"],
                "messages": [{"role": "system", "content": req["system"]},
                             {"role": "user", "content": req["user"]}],
                **req["extra_body"]}
        if req["temperature"] is not None:
            body["temperature"] = req["temperature"]
        data = json.dumps(body).encode()
        for attempt in range(retries):
            try:
                r = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(r, timeout=600) as resp:
                    out = json.loads(resp.read())
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                code = getattr(e, "code", None)
                if code is not None and code < 500 and code != 429 or attempt == retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt))
        u = out.get("usage") or {}
        return out["choices"][0]["message"]["content"] or "", {
            "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
    return call

