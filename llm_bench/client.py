"""Запросы к серверу с API OpenAI и время по часам клиента."""
from __future__ import annotations

import ipaddress
import json
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import BenchError


def in_local_net(host: str) -> bool:
    """Адрес в локальной сети: системный прокси для него только помешает."""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".internal"))


class Server:
    def __init__(self, url: str, key: str | None = None, timeout: float = 600):
        self.url = url.rstrip("/")
        if "://" not in self.url:
            self.url = "http://" + self.url
        if not urlsplit(self.url).path:  # http://host:8000 → http://host:8000/v1
            self.url += "/v1"
        self.root = re.sub(r"/v\d+$", "", self.url)
        self.host = urlsplit(self.url).hostname or ""
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = "Bearer " + key
        self.timeout = timeout
        self.model = ""
        self.extra: dict = {}  # поля, которые выключают рассуждения
        self.opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if in_local_net(self.host) else []))

    def get(self, url: str, timeout: float = 10) -> str:
        try:
            with self.opener.open(urllib.request.Request(url, headers=self.headers), timeout=timeout) as r:
                return r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            e.close()
            raise

    def get_json(self, path: str, timeout: float = 3) -> dict:
        """Необязательный адрес сервера: если его нет, вернёт пустой словарь."""
        try:
            d = json.loads(self.get(self.root + path, timeout))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def models(self, timeout: float = 10) -> list[dict]:
        try:
            d = json.loads(self.get(self.url + "/models", timeout))
        except urllib.error.HTTPError as e:
            hint = " — нужен ключ: --ask-key или LLM_BENCH_API_KEY" if e.code in (401, 403) else ""
            raise BenchError(f"{self.url}/models: HTTP {e.code}{hint}") from e
        except (OSError, ValueError) as e:
            raise BenchError(f"сервер не отвечает на {self.url}: {e}") from e
        data = d.get("data") if isinstance(d, dict) else None
        if not isinstance(data, list):
            raise BenchError(f"{self.url}/models: это не API OpenAI")
        return [m for m in data if isinstance(m, dict) and m.get("id")]

    def chat(self, content, max_tokens: int, **extra) -> dict:
        """Один запрос потоком. Ошибка — в поле error, исключений нет."""
        body = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, **self.extra, **extra}
        r = dict(error=None, text="", reasoning="", tools={}, usage=None, timings=None,
                 first_chars=0, chars=0, start=time.perf_counter(), first=None, last=None, end=None)
        try:
            req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), self.headers)
            with self.opener.open(req, timeout=self.timeout) as resp:
                for line in resp:
                    if line.startswith(b"data:") and b"[DONE]" not in line[:16]:
                        self._chunk(r, json.loads(line[5:]))
        except urllib.error.HTTPError as e:
            with e:
                r["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
        except (OSError, ValueError) as e:
            r["error"] = f"{type(e).__name__}: {e}"
        r["end"] = time.perf_counter()
        if not r["error"] and r["first"] is None:
            r["error"] = "пустой ответ"
        return measure(r)

    @staticmethod
    def _chunk(r: dict, d: dict) -> None:
        if d.get("error"):
            r["error"] = str(d["error"])[:300]
        r["usage"] = d.get("usage") or r["usage"]
        r["timings"] = d.get("timings") or r["timings"]
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            text = delta.get("content") or ""
            think = delta.get("reasoning_content") or delta.get("reasoning") or ""
            size = len(text) + len(think)
            r["text"] += text
            r["reasoning"] += think
            for c in delta.get("tool_calls") or []:
                f = c.get("function") or {}
                slot = r["tools"].setdefault(c.get("index", 0), {"name": "", "arguments": ""})
                slot["name"] += f.get("name") or ""
                slot["arguments"] += f.get("arguments") or ""
                size += len(f.get("name") or "") + len(f.get("arguments") or "")
            if size:
                now = time.perf_counter()
                if r["first"] is None:
                    r["first"], r["first_chars"] = now, size
                r["last"] = now
                r["chars"] += size


def measure(r: dict) -> dict:
    """Времена и скорости из отметок потока."""
    usage = r["usage"] or {}
    r["out"], r["prompt"] = usage.get("completion_tokens"), usage.get("prompt_tokens")
    r["total"] = r["end"] - r["start"]
    r["ttft"] = r["first"] - r["start"] if r["first"] else None
    r["tps"] = None
    if r["out"] and r["first"] and r["last"] - r["first"] > 0.02:
        # Первый кусок пришёл до начала отсчёта: вычитаем его долю токенов.
        rest = r["out"] * (1 - r["first_chars"] / r["chars"])
        r["tps"] = rest / (r["last"] - r["first"])
    return r
