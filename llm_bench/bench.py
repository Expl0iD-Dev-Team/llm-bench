"""Сами замеры."""
from __future__ import annotations

import base64
import contextlib
import json
import re
import threading
import time
from statistics import median

from . import BenchError
from .client import Server
from .fmt import bold, dim, green, klen, num, red, yellow
from .machine import Sampler
from .workloads import SCAN_EXPECT, WORKLOADS, filler, scan_png, tagged

FORMAT = 2

PRESETS = {
    # tokens — длина ответа; repeats — повторы (берётся медиана)
    "quick": dict(tokens=192, repeats=1, prompts=[1000, 8000], conc=[1, 4]),
    "standard": dict(tokens=256, repeats=2, prompts=[1000, 4000, 16000, 32000], conc=[1, 2, 4, 8]),
    "full": dict(tokens=512, repeats=3, prompts=[1000, 4000, 16000, 32000, 64000, 128000],
                 conc=[1, 2, 4, 8, 16]),
}

CHECKS = [("stream", "Поток и счётчик токенов"), ("no_think", "Рассуждения отключаются"),
          ("json_schema", "Ответ строго по JSON-схеме"), ("tools", "Вызов инструментов"),
          ("vision", "Распознавание скана")]

# Как выключить рассуждения: у моделей и движков по-разному, берём первое, что сработало.
NO_THINK = [{"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
            {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"}},
            {"chat_template_kwargs": {"enable_thinking": False}},
            {"chat_template_kwargs": {"thinking": False}},
            {"reasoning_effort": "none"},
            {}]

# Счётчики движков в /metrics: сколько запросов уже выполняется и ждёт.
BUSY = ["vllm:num_requests_running", "vllm:num_requests_waiting", "sglang:num_running_reqs", "sglang:num_queue_reqs",
        "llamacpp:requests_processing", "llamacpp:requests_deferred"]
DRAFTED, ACCEPTED = "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total"


def metrics(srv: Server) -> dict[str, float]:
    """Счётчики Prometheus из /metrics (сумма по меткам); если их нет — пусто."""
    out: dict[str, float] = {}
    with contextlib.suppress(OSError, ValueError):
        for line in srv.get(srv.root + "/metrics", 5).splitlines():
            m = re.match(r"([a-z_]+:\w+)(?:\{.*\})?\s+([\d.eE+-]+)$", line)
            if m:
                out[m[1]] = out.get(m[1], 0) + float(m[2])
    return out


def find_no_think(srv: Server) -> dict:
    """Подобрать параметр, который выключает рассуждения (и прогреть сервер)."""
    works = None
    err = ""
    for extra in NO_THINK:
        srv.extra = extra
        r = srv.chat(tagged("Сколько будет 17 × 23 + 48? Ответь одним числом."), 300)
        if r["error"]:
            err = r["error"]
            continue
        if not r["reasoning"].strip() and "<think" not in r["text"]:
            return dict(ok=True, detail="")
        works = extra
    if works is None:
        raise BenchError(f"модель не отвечает: {err}")
    srv.extra = works
    return dict(ok=False, detail="скорость посчитана вместе с рассуждениями")


def check_json(srv: Server) -> dict:
    # Просим НЕ JSON: если ответ всё равно по схеме, сервер её действительно держит.
    schema = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["договор", "акт"]},
              "pages": {"type": "integer"}}, "required": ["kind", "pages"], "additionalProperties": False}
    r = srv.chat("Расскажи одним предложением, чем договор отличается от акта.", 200, response_format={
        "type": "json_schema", "json_schema": {"name": "doc", "schema": schema, "strict": True}})
    if r["error"]:
        return dict(ok=False, detail=r["error"])
    try:
        d = json.loads(r["text"])
        ok = set(d) == {"kind", "pages"} and d["kind"] in ("договор", "акт") and type(d["pages"]) is int
    except (ValueError, TypeError):
        ok = False
    return dict(ok=ok, detail="" if ok else "схема принята, но не соблюдена")


def check_tools(srv: Server) -> dict:
    tools = [{"type": "function", "function": {
        "name": "search_documents", "description": "Поиск по документам пользователя",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    r = srv.chat("Найди в моих документах срок поставки по договору № 15/2026.", 300, tools=tools, tool_choice="auto")
    if r["error"]:
        return dict(ok=False, detail=r["error"])
    for c in r["tools"].values():
        with contextlib.suppress(ValueError, AttributeError):
            if c["name"] == "search_documents" and json.loads(c["arguments"]).get("query"):
                return dict(ok=True, detail="")
    return dict(ok=False, detail="модель не вызвала инструмент")


def check_vision(srv: Server) -> tuple[dict, dict | None]:
    img = base64.b64encode(scan_png()).decode()
    r = srv.chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                  {"type": "text", "text": "Перепиши весь текст страницы в Markdown, таблицу — таблицей."}], 1000)
    if r["error"]:
        return dict(ok=False, detail=r["error"]), None
    flat = "".join(r["text"].split())
    miss = [w for w in SCAN_EXPECT if w not in flat]
    if len(miss) == len(SCAN_EXPECT):  # картинку не увидели: время такого ответа ничего не значит
        return dict(ok=False, detail="модель не прочитала картинку"), None
    return (dict(ok=not miss, detail="не найдено: " + ", ".join(miss) if miss else ""),
            dict(seconds=r["total"], ttft=r["ttft"], out=r["out"], found=len(SCAN_EXPECT) - len(miss),
                 expected=len(SCAN_EXPECT)))


def spread(vals: list[float]) -> dict:
    return dict(value=median(vals), min=min(vals), max=max(vals)) if vals else dict(value=None, min=None, max=None)


def run_parallel(srv: Server, n: int, tokens: int) -> list[dict]:
    """n одновременных запросов: проза и код поровну, у каждого своя метка."""
    res: list = [None] * n
    gate = threading.Barrier(n)

    def one(i):
        prompt = tagged(WORKLOADS[i % 2][2])
        gate.wait()
        res[i] = srv.chat(prompt, tokens)
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def step(title: str) -> None:
    print("\n" + green("▌ ") + bold(title), flush=True)


def bench(srv: Server, p: dict, meta: dict, smp: Sampler, limit: float = 180) -> dict:
    """limit — предел на один запрос, с: на медленной машине длинные промпты и большая
    нагрузка пропускаются, а не идут часами."""
    t0 = time.perf_counter()
    res = dict(format=FORMAT, meta=meta, settings=p, checks={}, workloads=[], prefill=[], concurrency=[],
               scan=None, draft=None, resources=None, errors=[])

    def fail(where, text):
        res["errors"].append(f"{where}: {text}")
        print("  " + red("✗ ") + f"{where}: {text[:160]}", flush=True)

    def too_long(label, seconds):
        if seconds <= limit:
            return False
        print(dim(f"  {label}: пропущено, займёт около {seconds:.0f} с (предел --limit {limit:.0f})"), flush=True)
        return True

    try:
        before = metrics(srv)
        busy = sum(before.get(k, 0) for k in BUSY)
        if busy:
            meta["busy"] = int(busy)
            print(yellow(f"! На сервере уже выполняются чужие запросы ({int(busy)}): цифры будут занижены."))

        step("Совместимость")
        res["checks"]["no_think"] = find_no_think(srv)
        meta["request_extra"] = srv.extra
        probe = srv.chat(tagged(filler(4000, 1) + "\nОтветь одним словом: ОК."), 4)
        if probe["error"]:
            raise BenchError(probe["error"])
        if not probe["prompt"]:
            raise BenchError("сервер не присылает usage в потоке (stream_options.include_usage): "
                             "число токенов неизвестно, скорость посчитать нельзя")
        per_token = 4000 / probe["prompt"]
        res["checks"]["stream"] = dict(ok=True, detail="")
        res["checks"]["json_schema"] = check_json(srv)
        res["checks"]["tools"] = check_tools(srv)
        res["checks"]["vision"], res["scan"] = check_vision(srv)
        for key, label in CHECKS:
            c = res["checks"][key]
            print(f"  {green('✓') if c['ok'] else red('✗')} {label}"
                  + (dim("  " + c["detail"][:110]) if c["detail"] else ""), flush=True)

        step("Один запрос: скорость генерации")
        mid = metrics(srv)
        drafted = accepted = 0
        for key, label, prompt in WORKLOADS:
            tps, ttft, out = [], [], []
            for _ in range(p["repeats"]):
                r = srv.chat(tagged(prompt), p["tokens"])
                if r["error"] or r["tps"] is None:
                    fail(label, r["error"] or "ответ пришёл одним куском, скорость не измерить")
                    continue
                tps.append(r["tps"])
                ttft.append(r["ttft"])
                out.append(r["out"])
                drafted += (r["timings"] or {}).get("draft_n") or 0
                accepted += (r["timings"] or {}).get("draft_n_accepted") or 0
            row = dict(key=key, label=label, tps=spread(tps), ttft=spread(ttft), out=out)
            res["workloads"].append(row)
            print(f"  {label:<20} {num(row['tps']['value']):>7} ток/с   первый токен "
                  f"{num(row['ttft']['value'], 2)} с", flush=True)
        after = metrics(srv)
        if after.get(DRAFTED, 0) > mid.get(DRAFTED, 0):
            drafted = after[DRAFTED] - mid.get(DRAFTED, 0)
            accepted = after.get(ACCEPTED, 0) - mid.get(ACCEPTED, 0)
        if drafted:
            res["draft"] = accepted / drafted
            print(f"  {'Черновики приняты':<20} {num(100 * res['draft'], 0):>7} %")

        step("Чтение промпта")
        speed = probe["prompt"] / probe["ttft"]
        for n in p["prompts"]:
            if meta.get("context") and n + 200 > meta["context"]:
                print(dim(f"  {klen(n)}: пропущено, контекст модели {meta['context']}"))
                continue
            if too_long(klen(n), n / speed):
                break
            tps, ttft, real = [], [], []
            for i in range(p["repeats"] if n <= 32000 else 1):
                r = srv.chat(tagged(filler(int(n * per_token), n + i) + "\nОтветь одним словом: ОК."), 4)
                if r["error"]:
                    fail(f"промпт {klen(n)}", r["error"])
                    break
                if r["prompt"] < 0.7 * n:  # Ollama молча обрезает промпт до своего num_ctx
                    fail(f"промпт {klen(n)}", f"сервер принял только {r['prompt']} токенов: увеличьте его контекст")
                    break
                tps.append(r["prompt"] / r["ttft"])
                ttft.append(r["ttft"])
                real.append(r["prompt"])
            if not tps:
                break
            row = dict(target=n, tokens=int(median(real)), tps=spread(tps), ttft=spread(ttft))
            res["prefill"].append(row)
            speed = row["tps"]["value"]
            print(f"  {klen(n):>5} токенов {num(speed):>10} ток/с   первый токен "
                  f"{num(row['ttft']['value'], 2)} с", flush=True)

        step("Несколько запросов сразу")
        for n in p["conc"]:
            if res["concurrency"] and too_long(f"{n} сразу", n * p["tokens"] / res["concurrency"][-1]["total_tps"]):
                break
            totals, good, a = [], [], time.perf_counter()
            for _ in range(p["repeats"]):
                rs = run_parallel(srv, n, p["tokens"])
                for r in rs:
                    if r["error"]:
                        fail(f"{n} сразу", r["error"])
                done = [r for r in rs if not r["error"] and r["out"]]
                if done:
                    good += done
                    totals.append(sum(r["out"] for r in done)
                                  / (max(r["end"] for r in rs) - min(r["start"] for r in rs)))
            if not totals:
                continue
            each = [r["tps"] for r in good if r["tps"]]
            row = dict(n=n, ok=len(good), total_tps=median(totals), each_tps=median(each) if each else None,
                       ttft=median(r["ttft"] for r in good), ttft_max=max(r["ttft"] for r in good),
                       **smp.stats(a, time.perf_counter()))
            res["concurrency"].append(row)
            print(f"  {n:>3} сразу {num(row['total_tps']):>9} ток/с всего   {num(row['each_tps']):>6} на запрос   "
                  f"первый токен до {num(row['ttft_max'], 2)} с", flush=True)
        res["resources"] = smp.stats(t0, time.perf_counter())
    finally:
        smp.close()
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    return res
