"""Команды: run — замерить, report — сравнить, servers — что запущено."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from . import BenchError, __version__
from .bench import PRESETS, bench
from .discover import find_servers, pick
from .fmt import bold, green, red, yellow
from .machine import Sampler, machine_info
from .results import MAX_RUNS, latest_runs, load_run, table, warnings

RESULTS = Path("results")


def draw(runs: list[dict], out: Path) -> None:
    try:
        from . import render
    except ImportError as e:
        print(yellow(f"\nКартинка не построена: нет модуля {e.name}. Данные сохранены.")
              + "\nПоставьте matplotlib (pip install matplotlib) и выполните llm-bench report.")
        return
    render.draw(runs, out, warnings(runs))
    print(f"Картинка: {out}")


def api_key(a) -> str | None:
    return getpass.getpass("Ключ API: ").strip() if a.ask_key else os.environ.get("LLM_BENCH_API_KEY")


def cmd_run(a) -> None:
    srv, info, local = pick(api_key(a), a.url, a.model, a.timeout)
    local = local and not a.remote
    p = dict(PRESETS[a.preset], preset=a.preset)
    for name in ("tokens", "repeats", "prompts", "conc"):
        if getattr(a, name):
            p[name] = getattr(a, name)
            p["preset"] = "свой"
    machine = machine_info(a.gpus) if local else dict(label="удалённый сервер")
    if a.machine:
        machine["label"] = a.machine
    now = datetime.now()
    meta = dict(name=a.name or info["name"], model=info["name"], engine=info["engine"], context=info["context"],
                machine=machine, date=now.strftime("%Y-%m-%d %H:%M:%S"), version=__version__)
    print(green("━" * 64) + "\n" + bold(f"  ТЕСТ МОДЕЛИ  {meta['name']}")
          + f"\n  {' · '.join(x for x in (meta['engine'], srv.url, 'режим ' + p['preset']) if x)}"
          + f"\n  {machine['label']}\n" + green("━" * 64))
    if not local:
        print(yellow("! Сервер на другой машине: мощность, температура и память не измеряются."))
    res = bench(srv, p, meta, Sampler(local, a.gpus), a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]+", "-", meta["name"]).strip("-") or "model"
    path = a.out / f"{slug}-{now:%Y%m%d-%H%M%S}.json"
    while path.exists():  # второй замер с тем же именем в ту же секунду
        path = path.with_stem(path.stem + "-2")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    table([res])
    for w in warnings([res]):
        print(yellow("! " + w))
    print(f"\nЗамер занял {meta['seconds']:.0f} с. Данные: {path}")
    draw([res], path.with_suffix(".png"))
    if len(latest_runs(a.out)[0]) > 1:
        print("Сравнить с прошлыми замерами: "
              + bold("llm-bench report" + ("" if a.out == RESULTS else f" {a.out}")))


def cmd_report(a) -> None:
    if len(a.files) == 1 and a.files[0].is_dir():
        folder, chosen = a.files[0], []
    else:
        folder, chosen = RESULTS, a.files
    files, other = (chosen, []) if chosen else latest_runs(folder)
    if not files:
        raise BenchError(f"в {folder.resolve()} нет замеров — сначала llm-bench run")
    if len(files) > MAX_RUNS:
        raise BenchError(f"на одной картинке не больше {MAX_RUNS} замеров, передано {len(files)}")
    runs = [load_run(f) for f in files]
    if not chosen:
        print("Последние замеры с одинаковыми настройками:")
        for f, r in zip(files, runs):
            print(f"  {r['meta']['name']:<28} {r['meta']['machine']['label']:<34} {r['meta']['date'][:16]}   {f.name}")
        if other:
            print(yellow(f"! Не вошли, замерены с другими настройками: {', '.join(other)}"))
    if a.names:
        names = [x.strip() for x in a.names.split(",")]
        if len(names) != len(runs):
            raise BenchError(f"подписей {len(names)}, а замеров {len(runs)}")
        for r, n in zip(runs, names):
            r["meta"]["label"] = n
    table(runs)
    for w in warnings(runs):
        print(yellow("! " + w))
    out = a.out or files[0].parent / f"compare-{datetime.now():%Y%m%d-%H%M%S}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(runs, out)


def cmd_servers(a) -> None:
    key = api_key(a)
    print("Машина: " + machine_info()["label"])
    found, locked = find_servers(key)
    for f in found:
        ids = ", ".join(m["id"] for m in f["loaded"]) or "модель не загружена"
        print(f"  {f['url']:<34} {f['engine'] or '?':<24} {ids}")
    for url in locked:
        print(f"  {url:<34} нужен ключ: --ask-key")
    if not found and not locked:
        print("  Работающих серверов на обычных портах и в docker не найдено.")


def positive(s: str) -> int:
    if int(s) < 1:
        raise argparse.ArgumentTypeError("нужно целое число больше нуля")
    return int(s)


def int_list(s: str) -> list[int]:
    return sorted({positive(x) for x in s.split(",")})


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="llm-bench", description="Тестер скорости языковых моделей на локальных серверах")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="замерить модель, запущенную сейчас")
    r.add_argument("--url", help="адрес API, например http://127.0.0.1:8000/v1 (по умолчанию найдёт сам)")
    r.add_argument("--model", help="имя модели, если на сервере их несколько")
    r.add_argument("--name", help="подпись на графиках (по умолчанию — имя модели или каталог весов)")
    r.add_argument("--machine", help="подпись машины (по умолчанию — видеокарта и её память)")
    r.add_argument("--preset", choices=PRESETS, default="standard",
                   help="quick — прикидка, standard — обычный, full — длинные промпты и больше повторов")
    r.add_argument("--tokens", type=positive, help="длина ответа, токенов")
    r.add_argument("--repeats", type=positive, help="повторы каждого замера")
    r.add_argument("--prompts", type=int_list, help="длины промпта через запятую: 1000,16000")
    r.add_argument("--conc", type=int_list, help="сколько запросов сразу, через запятую: 1,4,16")
    r.add_argument("--limit", type=float, default=180,
                   help="пропускать длинные промпты и нагрузку, если один прогон займёт дольше, с (180)")
    r.add_argument("--gpus", help="номера видеокарт NVIDIA, на которых работает модель: 0,1 (по умолчанию все)")
    r.add_argument("--remote", action="store_true",
                   help="сервер на другой машине, хотя адрес локальный (туннель): не снимать датчики этой")
    r.add_argument("--ask-key", action="store_true", help="спросить ключ API (ввод скрыт); иначе LLM_BENCH_API_KEY")
    r.add_argument("--timeout", type=float, default=600, help="предел ожидания одного запроса, с")
    r.add_argument("--out", type=Path, default=RESULTS, help="каталог результатов (по умолчанию ./results)")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("report", help="таблица и картинка по сохранённым замерам")
    c.add_argument("files", type=Path, nargs="*",
                   help=f"файлы .json (до {MAX_RUNS}) или каталог; без них — последние замеры из ./results")
    c.add_argument("--names", help="свои подписи через запятую, по порядку замеров")
    c.add_argument("-o", "--out", type=Path, help="куда сохранить PNG")
    c.set_defaults(fn=cmd_report)
    s = sub.add_parser("servers", help="показать машину и запущенные серверы")
    s.add_argument("--ask-key", action="store_true", help="спросить ключ API (ввод скрыт)")
    s.set_defaults(fn=cmd_servers)
    return ap


def main(argv: list[str] | None = None) -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        a.fn(a)
    except BenchError as e:
        sys.exit(red("Ошибка: ") + str(e))
    except KeyboardInterrupt:
        sys.exit("\nПрервано, результат не сохранён.")
