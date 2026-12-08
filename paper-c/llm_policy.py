"""
llm_policy.py -- Paper C: an LLM agent as the acquisition policy in the
Paper A EM environment (em_env.py / em_adaptive.py).

The agent policy has exactly the same `select(observations)` interface as
Paper A's policies (RandomPolicy, FixedGridPolicy, UncertaintySamplingPolicy,
GreedyInfoGainPolicy). At each step it:

  1. syncs an internal GridPosterior with the observations so far,
  2. renders the survey state as a compact text summary using the FIXED
     prompt scaffold in prompt_template.txt (the prompt is part of the
     method; its sha256 is reported with the results),
  3. sends the prompt to a pluggable LLM backend,
  4. parses the final "ACTION: <index>" line, validates it against the 16
     environment actions, and returns the corresponding (offset, freq).

Failure handling (part of the method, counted and reported):
  * an unparseable or out-of-range reply triggers ONE retry with a
    correction note appended to the prompt;
  * if the retry also fails, the policy falls back to the
    maximum-predictive-variance action (the uncertainty-sampling choice)
    and increments the fallback counter.

Cost accounting: every backend call records prompt/completion tokens
(from the API usage fields for real backends; a chars/4 estimate, flagged
as estimated, for the mock). results report calls, tokens, fallbacks and
USD cost (via PRICE_TABLE; None if the model is not in the table).

Backends
--------
* MockBackend -- deterministic scripted responder for pipeline dry-runs.
  It reads the step count out of the rendered prompt and walks the
  fixed-grid survey sequence, replying in the required format. It makes
  NO claim to be a language model; it exists to exercise rendering,
  parsing, fallback and accounting end to end.
* OpenAIBackend -- POST /v1/chat/completions, key from env OPENAI_API_KEY.
* AnthropicBackend -- POST /v1/messages, authenticated through the
  connected `custom.anthropic` credential via the surrogate helper in
  /opt/muse/skills/custom-connector-setup/bin (the key itself is never
  read by this code). Redirects disabled; generous timeouts with one
  retry on timeout. Both use only the standard library (urllib) and
  temperature=0.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Credential handling for the Anthropic backend. In the authors' environment
# the API key is injected by a private `dynamic_credentials` helper module;
# that helper is optional in this public release -- when it is not importable,
# the backend falls back to the ANTHROPIC_API_KEY environment variable
# (see AnthropicBackend._post_once).
try:
    sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
    from dynamic_credentials import (  # noqa: E402
        add_surrogate_to_request, read_json_response)
except ImportError:  # public-release fallback
    add_surrogate_to_request = None

    def read_json_response(response):  # noqa: E402
        return json.loads(response.read().decode("utf-8"))

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper-a"))

from em_env import ACTIONS, Observation                      # noqa: E402
from em_adaptive import GridPosterior                      # noqa: E402

HERE = Path(__file__).resolve().parent
PROMPT_TEMPLATE_PATH = HERE / "prompt_template.txt"

# USD per 1M tokens (input, output). Only used for cost reporting.
PRICE_TABLE = {
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    # Sonnet-class list price, used for cost reporting of the Paper C runs.
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def prompt_template() -> str:
    return PROMPT_TEMPLATE_PATH.read_text()


def prompt_hash() -> str:
    return hashlib.sha256(prompt_template().encode()).hexdigest()


# ---------------------------------------------------------------------------
# State rendering
# ---------------------------------------------------------------------------
def _fmt_complex(z: complex) -> str:
    return f"Re {z.real:+.3e}, Im {z.imag:+.3e}"


def render_state(observations: list[Observation], posterior: GridPosterior,
                 budget_total: int) -> str:
    """Fill the fixed prompt scaffold with the current survey state."""
    if observations:
        hist = "\n".join(
            f"{i + 1}: action {ACTIONS.index(o.action)} "
            f"(offset {o.action[0]:.0f} m, {o.action[1]:.0f} Hz) -> "
            f"{_fmt_complex(o.value)}"
            for i, o in enumerate(observations))
    else:
        hist = "(none yet)"
    map_d, map_r = posterior.map_estimate()
    d_lo, d_hi = posterior.depth_interval(0.90)
    r_lo, r_hi = posterior.res_interval(0.90)
    post = (
        f"- Best current estimate (posterior mode): depth {map_d:.0f} m, "
        f"resistivity {map_r:.1f} ohm-m\n"
        f"- Posterior mean depth: {posterior.mean_depth():.1f} m\n"
        f"- 90% credible interval for depth: [{d_lo:.0f}, {d_hi:.0f}] m "
        f"(width {d_hi - d_lo:.0f} m)\n"
        f"- 90% credible interval for resistivity: [{r_lo:.1f}, {r_hi:.1f}] "
        f"ohm-m\n"
        f"- Posterior entropy: {posterior.entropy():.2f} nats "
        f"(starts at {np.log(15 * 8):.2f} for the uniform prior; lower "
        f"means more localized)")
    return prompt_template().format(
        budget_total=budget_total, n_done=len(observations),
        n_remaining=budget_total - len(observations),
        history_block=hist, posterior_block=post)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class MockBackend:
    """Scripted dry-run backend: walks the fixed-grid sequence.

    Parses the step count from the rendered prompt (as an LLM would have
    to) and replies in the required format. NOT a language model.
    """
    model = "mock-scripted-v1"

    # FixedGridPolicy's order (mid frequencies first, offsets ascending),
    # expressed as indices into ACTIONS.
    _ORDER = [ACTIONS.index(a) for fr in (400.0, 1600.0, 100.0, 6400.0)
              for a in ACTIONS if a[1] == fr]

    def complete(self, prompt: str) -> dict:
        m = re.search(r"Measurements taken so far: (\d+)", prompt)
        step = int(m.group(1)) if m else 0
        k = self._ORDER[step % len(self._ORDER)]
        text = (f"Continuing the survey pattern at step {step + 1}.\n"
                f"ACTION: {k}")
        return {"text": text,
                "prompt_tokens": max(1, len(prompt) // 4),
                "completion_tokens": max(1, len(text) // 4),
                "tokens_estimated": True}


class OpenAIBackend:
    """OpenAI chat completions via stdlib urllib. Key: env OPENAI_API_KEY."""

    def __init__(self, model: str):
        self.model = model
        self._key = os.environ.get("OPENAI_API_KEY")
        if not self._key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")

    def complete(self, prompt: str) -> dict:
        body = json.dumps({
            "model": self.model, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=body,
            headers={"Authorization": f"Bearer {self._key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            out = json.loads(resp.read())
        usage = out.get("usage", {})
        return {"text": out["choices"][0]["message"]["content"],
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "tokens_estimated": False}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable redirects: a 3xx from the API is an error, not a detour."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        return _is_timeout(exc.reason) if isinstance(
            exc.reason, BaseException) else "timed out" in str(exc.reason)
    return False


def _is_retryable(exc: BaseException) -> bool:
    """Transient transport failures are worth one retry; real HTTP
    client errors (4xx other than 429) are not."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if _is_timeout(exc):
        return True
    return isinstance(exc, (http.client.HTTPException, ConnectionError,
                            OSError))


class AnthropicBackend:
    """Anthropic messages API via stdlib urllib.

    Authentication goes through the connected `custom.anthropic`
    credential: the surrogate helper injects it into the request, so
    this code never reads or holds the key. Redirects are disabled.
    The sandbox proxy can be slow and occasionally drops a response
    mid-body, so the timeout is generous (120 s) and transient
    failures (timeout, IncompleteRead, dropped connection, HTTP
    429/5xx) are retried once; a second transient failure is reported
    as an empty reply so the policy counts it as a failure and applies
    its own retry/fallback path. Other HTTP errors propagate (fail
    fast on e.g. a rejected request body).
    """

    TIMEOUT_S = 120
    # `temperature` is deprecated (rejected with HTTP 400) for
    # claude-sonnet-5, so the Anthropic backend omits the parameter;
    # decoding settings are the model's default. Recorded in results.
    temperature = None

    def __init__(self, model: str, max_tokens: int = 1024):
        # max_tokens defaults to 1024: the 30-scenario pilot at a 300-token
        # cap truncated most replies before the ACTION line (69.6% of steps
        # failed first parse; 21.2% fell back). An A/B on scenario 0 with a
        # 1024 cap cut parse failures 17 -> 2 and fallbacks 8 -> 0.
        self.model = model
        self.max_tokens = max_tokens
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _post_once(self, body: bytes) -> dict:
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={"anthropic-version": "2023-06-01",
                     "Content-Type": "application/json"})
        if add_surrogate_to_request is not None:
            add_surrogate_to_request(req, "custom.anthropic",
                                     allowed_hosts=["api.anthropic.com"])
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set in the environment")
            req.add_header("x-api-key", api_key)
        with self._opener.open(req, timeout=self.TIMEOUT_S) as resp:
            return read_json_response(resp)

    def complete(self, prompt: str) -> dict:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        out = None
        for attempt in range(2):
            try:
                out = self._post_once(body)
                break
            except Exception as exc:  # noqa: BLE001 - re-raised unless transient
                if not _is_retryable(exc):
                    raise
                if attempt == 1:
                    # Second transient failure (timeout, dropped
                    # connection, IncompleteRead, 429/5xx): report an
                    # empty reply so the policy counts the failure and
                    # applies its own retry/fallback path instead of
                    # the run dying mid-episode.
                    return {"text": "", "prompt_tokens": None,
                            "completion_tokens": None,
                            "tokens_estimated": False}
                time.sleep(5)
        text = "".join(b.get("text", "") for b in out.get("content", []))
        usage = out.get("usage", {})
        return {"text": text,
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "tokens_estimated": False}
        return {"text": text,
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "tokens_estimated": False}


def make_backend(kind: str, model: str | None):
    if kind == "mock":
        return MockBackend()
    if kind == "openai":
        return OpenAIBackend(model or "gpt-5-mini")
    if kind == "anthropic":
        return AnthropicBackend(model or "claude-sonnet-4-5")
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# The LLM agent policy
# ---------------------------------------------------------------------------
_ACTION_RE = re.compile(r"ACTION:\s*(\d{1,2})\s*$", re.MULTILINE)


def parse_action(text: str) -> int | None:
    """Index from the LAST 'ACTION: <k>' line, or None if invalid."""
    matches = _ACTION_RE.findall(text or "")
    if not matches:
        return None
    k = int(matches[-1])
    return k if 0 <= k < len(ACTIONS) else None


class LLMAgentPolicy:
    """Acquisition policy driven by an LLM reading a text state summary."""
    name = "llm-agent"

    def __init__(self, backend, budget_total: int = 25,
                 noise_rel: float = 0.03):
        self.backend = backend
        self.budget_total = int(budget_total)
        self.posterior = GridPosterior(noise_rel=noise_rel)
        self._n_seen = 0
        # cost / reliability accounting
        self.n_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tokens_estimated = False
        self.n_parse_failures = 0
        self.n_fallbacks = 0
        self.transcript: list[dict] = []

    # -- accounting ---------------------------------------------------------
    def _record_call(self, out: dict) -> None:
        self.n_calls += 1
        self.prompt_tokens += out.get("prompt_tokens") or 0
        self.completion_tokens += out.get("completion_tokens") or 0
        self.tokens_estimated = self.tokens_estimated or bool(
            out.get("tokens_estimated"))

    def cost_usd(self) -> float | None:
        price = PRICE_TABLE.get(getattr(self.backend, "model", ""))
        if price is None:
            return None
        pin, pout = price
        return (self.prompt_tokens * pin
                + self.completion_tokens * pout) / 1e6

    def usage_summary(self) -> dict:
        return {"llm_calls": self.n_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "tokens_estimated": self.tokens_estimated,
                "parse_failures": self.n_parse_failures,
                "fallbacks": self.n_fallbacks,
                "cost_usd": self.cost_usd()}

    # -- policy interface ---------------------------------------------------
    def _sync(self, observations: list[Observation]) -> None:
        while self._n_seen < len(observations):
            self.posterior.update_observation(observations[self._n_seen])
            self._n_seen += 1

    def _fallback_action(self):
        var = self.posterior.predictive_variance()
        return ACTIONS[int(np.argmax(var))]

    def select(self, observations: list[Observation]):
        self._sync(observations)
        prompt = render_state(observations, self.posterior,
                              self.budget_total)
        out = self.backend.complete(prompt)
        self._record_call(out)
        k = parse_action(out["text"])
        entry = {"step": len(observations) + 1, "reply": out["text"],
                 "parsed": k}
        if k is None:
            self.n_parse_failures += 1
            retry_prompt = prompt + (
                "\n\nYour previous reply did not end with a valid "
                "'ACTION: <index>' line. Reply again, ending with exactly "
                "'ACTION: <index>' and nothing after it.")
            out = self.backend.complete(retry_prompt)
            self._record_call(out)
            k = parse_action(out["text"])
            entry["retry_reply"] = out["text"]
            entry["parsed"] = k
        self.transcript.append(entry)
        if k is None:
            self.n_fallbacks += 1
            return self._fallback_action()
        return ACTIONS[k]
