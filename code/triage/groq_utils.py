"""
LLM helper using Groq API.
Free tier: 100K tokens/day, no credit card needed.
Get key: https://console.groq.com  (sign up → API Keys → Create)
"""

import os
import re
import time

from groq import APIConnectionError, Groq, RateLimitError

MODEL_LARGE = "llama-3.1-8b-instant"
MODEL_SMALL = "llama-3.1-8b-instant"

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def _parse_retry_secs(error_message: str) -> float:
    m = re.search(r"try again in\s+([\d.]+)m([\d.]+)s", error_message)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"(?:try again|retry) in\s+([\d.]+)s", error_message)
    if m:
        return float(m.group(1)) + 1.0
    return 15.0


def chat(
    _client,          # unused — kept for API compatibility with callers
    system: str,
    user_msg: str,
    max_tokens: int = 300,
    model: str = MODEL_SMALL,
    max_retries: int = 8,
) -> str:
    """Call Groq with automatic retry on rate-limit and network errors."""
    gc = _get_client()

    for attempt in range(max_retries):
        try:
            resp = gc.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content.strip()

        except RateLimitError as e:
            wait = min(_parse_retry_secs(str(e)), 65.0)
            if attempt < max_retries - 1:
                print(f"  [rate-limit] retry {attempt+1}/{max_retries-1} — waiting {wait:.0f}s...")
                _chunked_sleep(wait)
            else:
                raise

        except APIConnectionError as e:
            wait = min(5.0 * (2 ** attempt), 30.0)
            if attempt < max_retries - 1:
                print(f"  [network-error] retry {attempt+1}/{max_retries-1} — waiting {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError("Exceeded max retries for Groq API call")


def _chunked_sleep(seconds: float, chunk: float = 10.0):
    remaining = seconds
    while remaining > 0:
        time.sleep(min(chunk, remaining))
        remaining -= chunk
