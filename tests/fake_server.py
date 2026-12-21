"""Поддельный сервер моделей с известной скоростью: проверяем, что тестер меряет верно.

Ведёт себя как vLLM, llama.cpp, Ollama или LM Studio (различия, важные тестеру).
Запуск вручную:  python tests/fake_server.py vllm 8000 --decode 60 --prefill 4000
"""
from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCAN = "# ДОГОВОР ПОСТАВКИ № 15/2026\n1 250 000,00 руб. 30 апреля 2026 г. |Картридж HP 85A|12|4 900,00|"


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, engine="vllm", port=0, decode=1000.0, prefill=40000.0, cap=4000.0, chunk=2,
                 vision=True, schema=True, thinking="off", num_ctx=None, key=None, models=None, loaded=1,
                 host="127.0.0.1"):
        super().__init__((host, port), Handler)
        self.engine, self.decode, self.prefill, self.cap, self.chunk = engine, decode, prefill, cap, chunk
        self.vision, self.schema, self.thinking, self.num_ctx, self.key = vision, schema, thinking, num_ctx, key
        self.models = models or {"vllm": ["qwen4"], "llama.cpp": ["/home/user/models/gemma-Q4_K_M.gguf"],
                                 "ollama": ["qwen3:8b", "llama3.2:3b"], "lmstudio": ["a/model-1", "b/model-2"]}[engine]
        self.loaded = self.models[:loaded]
        self.live, self.drafted, self.images = 0, 0, set()
        self.lock = threading.Lock()
        self.url = f"http://127.0.0.1:{self.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def log_message(self, *a):
        pass

    def reply(self, code, body, kind="application/json"):
        data = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        if s.key and self.headers.get("Authorization") != "Bearer " + s.key:
            return self.reply(401, {"error": "key"})
        owner = {"vllm": "vllm", "llama.cpp": "llamacpp", "ollama": "library", "lmstudio": "organization_owner"}[s.engine]
        models = [{"id": m, "owned_by": owner} for m in s.models]
        if s.engine == "vllm":
            for m in models:
                m.update(root="/models/qwen4-35b-a3b-nvfp4", max_model_len=262144)
            models.append({"id": "my-lora", "owned_by": owner, "parent": s.models[0]})
        pages = {("*", "/v1/models"): {"data": models},
                 ("vllm", "/version"): {"version": "0.36.0"},
                 ("vllm", "/metrics"): f'# HELP x\nvllm:num_requests_running{{m="q"}} {s.live}.0\n'
                                       f'vllm:spec_decode_num_draft_tokens_total{{m="q"}} {s.drafted}.0\n'
                                       f'vllm:spec_decode_num_accepted_tokens_total{{m="q"}} {s.drafted * 0.6}\n',
                 ("llama.cpp", "/props"): {"build_info": "b1234", "default_generation_settings": {"n_ctx": 8192}},
                 ("ollama", "/api/version"): {"version": "0.20.0"},
                 ("ollama", "/api/ps"): {"models": [{"name": m} for m in s.loaded]},
                 ("lmstudio", "/api/v0/models"): {"data": [
                     {"id": m, "type": "llm", "state": "loaded" if m in s.loaded else "not-loaded",
                      "loaded_context_length": 4096} for m in s.models]}}
        page = pages.get(("*", self.path)) or pages.get((s.engine, self.path))
        self.reply(200 if page else 404, page or {})

    def do_POST(self):
        s = self.server
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kwargs = q.get("chat_template_kwargs") or {}
        if s.engine == "vllm" and kwargs.get("reasoning_effort") == "none":
            return self.reply(400, {"error": "unsupported reasoning_effort"})
        if "response_format" in q and not s.schema:
            return self.reply(400, {"error": "response_format is not supported"})
        content = q["messages"][0]["content"]
        image = isinstance(content, list)
        if image:
            if not s.vision:
                return self.reply(400, {"error": "model has no vision"})
            s.images.add(base64.b64decode(content[0]["image_url"]["url"].split(",")[1]))
        prompt = 1500 if image else max(1, len(content) // 3)
        if s.num_ctx:
            prompt = min(prompt, s.num_ctx)
        # "off" — рассуждения выключает шаблон, "effort" — поле reasoning_effort, "always" — ничего
        thinks = s.thinking == "always" or (s.thinking == "effort" and q.get("reasoning_effort") != "none")
        with s.lock:
            s.live += 1
        try:
            self.answer(q, prompt, image, thinks)
        finally:
            with s.lock:
                s.live -= 1

    def answer(self, q, prompt, image, thinks):
        s = self.server
        time.sleep(prompt / s.prefill)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(d):
            self.wfile.write(b"data: " + json.dumps(d, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

        def delta(**k):
            event({"choices": [{"index": 0, "delta": k}]})
        delta(role="assistant", content="")
        if "tools" in q:
            delta(tool_calls=[{"index": 0, "function": {"name": "search_documents", "arguments": ""}}])
            delta(tool_calls=[{"index": 0, "function": {"arguments": '{"query":"срок"}'}}])
            out = 12
        elif "response_format" in q:
            delta(content='{"kind":"договор",')
            delta(content='"pages":1}')
            out = 9
        elif image:
            for i in range(0, len(SCAN), 16):
                delta(content=SCAN[i:i + 16])
            out = 60
        else:
            out, t = 0, time.perf_counter()
            while out < q["max_tokens"]:
                k = min(s.chunk, q["max_tokens"] - out)
                delta(**{"reasoning_content" if thinks else "content": "слов" * k})
                out += k
                with s.lock:
                    s.drafted += s.chunk
                    rate = min(s.decode, s.cap / s.live)
                t += k / rate
                time.sleep(max(0.0, t - time.perf_counter()))
        last = {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": out}}
        if s.engine == "llama.cpp":
            last["timings"] = {"draft_n": 100, "draft_n_accepted": 70}
        event(last)
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=["vllm", "llama.cpp", "ollama", "lmstudio"])
    ap.add_argument("port", type=int)
    ap.add_argument("--decode", type=float, default=60)
    ap.add_argument("--prefill", type=float, default=4000)
    ap.add_argument("--cap", type=float, default=250, help="предел на все запросы вместе, ток/с")
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    server = FakeServer(a.engine, a.port, decode=a.decode, prefill=a.prefill, cap=a.cap, host=a.host)
    print(server.url, flush=True)
    server.serve_forever()
