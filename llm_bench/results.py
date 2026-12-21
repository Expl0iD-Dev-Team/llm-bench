"""Сохранённые замеры: загрузка, выбор для сравнения, таблица в консоли."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

from . import BenchError
from .bench import CHECKS, FORMAT
from .fmt import bold, dim, green, klen, num, red
from .workloads import WORKLOADS

MAX_RUNS = 4  # больше четырёх цветов на графике уже не различить


def load_run(f: Path) -> dict:
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BenchError(f"{f}: {e}") from e
    if not isinstance(r, dict) or r.get("format") != FORMAT:
        raise BenchError(f"{f}: это не результат llm-bench")
    return r


def mode(r: dict) -> tuple:
    """Настройки, при разнице в которых замеры сравнивать нельзя."""
    s = r["settings"]
    return s["tokens"], s["repeats"], tuple(s["prompts"]), tuple(s["conc"])


def latest_runs(folder: Path) -> tuple[list[Path], list[str]]:
    """Последний замер каждой пары «модель + машина», от старых к новым. Берём только
    замеры с теми же настройками, что у самого свежего. Второе значение — модели,
    которые из-за этого не вошли."""
    runs = []
    for f in folder.glob("*.json"):
        with contextlib.suppress(BenchError):
            runs.append((f, load_run(f)))
    runs.sort(key=lambda x: x[1]["meta"]["date"], reverse=True)
    picked: dict[tuple, Path] = {}
    skipped = set()
    for f, r in runs:
        who = (r["meta"]["name"], r["meta"]["machine"]["label"])
        if mode(r) == mode(runs[0][1]):
            picked.setdefault(who, f)
        else:
            skipped.add(who)
    return list(picked.values())[:MAX_RUNS][::-1], sorted({w[0] for w in skipped - set(picked)})


def titles(runs: list[dict]) -> list[tuple[str, str]]:
    """Подпись и вторая строка под ней: чем замеры отличаются — моделью, машиной или
    и тем и другим."""
    if all(r["meta"].get("label") for r in runs):  # report --names
        return [(r["meta"]["label"], "") for r in runs]
    names = [r["meta"]["name"] for r in runs]
    machines = [r["meta"]["machine"]["label"] for r in runs]
    if len(set(machines)) == 1:
        machines = [""] * len(runs)
    elif len(set(names)) == 1:
        names, machines = machines, [""] * len(runs)
    return list(zip(names, machines))


def labels(runs: list[dict]) -> list[str]:
    return [" · ".join(x for x in t if x) for t in titles(runs)]


def headline(r: dict) -> dict:
    """Главные цифры прогона: их показывают и консоль, и картинка."""
    best = max(r["concurrency"], key=lambda c: c["total_tps"], default=None)
    power = best and best.get("power")
    res = r["resources"] or {}
    vram, ram = res.get("vram_gb"), res.get("ram_gb")
    return dict(prose=next((w["tps"]["value"] for w in r["workloads"] if w["key"] == "prose"), None),
                total=best and best["total_tps"], total_n=best and best["n"],
                prefill=max((x["tps"]["value"] for x in r["prefill"]), default=None),
                ttft=r["prefill"][0]["ttft"]["value"] if r["prefill"] else None,
                scan=(r["scan"] or {}).get("seconds"), draft=r["draft"],
                per_watt=best["total_tps"] / power if power else None,
                power_max=res.get("power_max"), temp_max=res.get("temp_max"),
                vram_gb=vram, ram_gb=ram, mem_gb=vram if vram is not None else ram)


def lookup(rows: list[dict], field: str, key, *path):
    """Значение из строки, где row[field] == key; None, если такой точки нет."""
    for x in rows:
        if x[field] == key:
            for k in path:
                x = x[k]
            return x
    return None


def warnings(runs: list[dict]) -> list[str]:
    out = []
    names = labels(runs)
    if len({mode(r) for r in runs}) > 1:
        out.append("Замеры сделаны с разными настройками, напрямую сравнивать нельзя.")
    out += [f"{n}: сервер был занят чужими запросами, цифры занижены."
            for n, r in zip(names, runs) if r["meta"].get("busy")]
    out += [f"{n}: ошибок в замерах — {len(r['errors'])}." for n, r in zip(names, runs) if r["errors"]]
    return out


def table(runs: list[dict]) -> None:
    heads = titles(runs)
    w0 = 36
    w = [max(14, min(34, max(map(len, h)) + 2)) for h in heads]
    line = green("━" * (w0 + sum(w)))

    def row(label, fn, digits=None, best=None):
        """best: max | min — подсветить лучшее значение, если моделей несколько."""
        vals = [fn(r) for r in runs]
        known = [v for v in vals if v is not None]
        top = best(known) if best and len(known) > 1 else None
        cells = [(green if v is not None and v == top else str)(f"{num(v, digits):>{x}}") for v, x in zip(vals, w)]
        print(f"    {label:<{w0 - 4}}" + "".join(cells))

    def group(title):
        print(dim("  " + title))

    lens = sorted({x["target"] for r in runs for x in r["prefill"]})
    print("\n" + line)
    for i, start in enumerate(("  ИТОГ", "")):  # вторая строка — машины, если они разные
        cells = [h[i] if len(h[i]) < x - 1 else h[i][:x - 3] + "…" for h, x in zip(heads, w)]
        if any(cells):
            print((dim if i else bold)(f"{start:<{w0}}" + "".join(f"{c:>{x}}" for c, x in zip(cells, w))))
    print(line)
    group("Генерация, один запрос, ток/с")
    for key, label, _ in WORKLOADS:
        row(label, lambda r: lookup(r["workloads"], "key", key, "tps", "value"), best=max)
    row("Черновики приняты, %", lambda r: r["draft"] and 100 * r["draft"], 0)
    group("Чтение промпта, ток/с")
    for n in lens:
        row(f"{klen(n)} токенов", lambda r: lookup(r["prefill"], "target", n, "tps", "value"), best=max)
    group("До первого токена, с")
    for n in lens:
        row(f"{klen(n)} токенов", lambda r: lookup(r["prefill"], "target", n, "ttft", "value"), 2, min)
    group("Запросов сразу, ток/с всего")
    for n in sorted({x["n"] for r in runs for x in r["concurrency"]}):
        row(str(n), lambda r: lookup(r["concurrency"], "n", n, "total_tps"), best=max)
    group("Скан и ресурсы")
    row("Распознать страницу, с", lambda r: headline(r)["scan"], 1, min)
    row("Память GPU занята, ГБ", lambda r: headline(r)["vram_gb"], 0)
    row("ОЗУ занято, ГБ", lambda r: headline(r)["ram_gb"], 0)
    row("Мощность GPU, макс., Вт", lambda r: headline(r)["power_max"], 0)
    row("Температура GPU, макс., °C", lambda r: headline(r)["temp_max"], 0)
    row("Токенов на джоуль", lambda r: headline(r)["per_watt"], 2, max)
    group("Совместимость")
    for key, label in CHECKS:
        marks = [r["checks"].get(key, {}).get("ok") for r in runs]
        print(f"    {label:<{w0 - 4}}" + "".join((green if m else red)(f"{'да' if m else 'НЕТ':>{x}}")
                                                 for m, x in zip(marks, w)))
    print(line)
    for name, r in zip(labels(runs), runs):
        for key, label in CHECKS:
            c = r["checks"].get(key) or {}
            if not c.get("ok") and c.get("detail"):
                print(dim(f"  {name}: {label} — {c['detail'][:150]}"))
