"""Картинка-отчёт: чёрный фон, зелёный акцент, один PNG 16:10.

Стиль похож на материалы NVIDIA, но логотипа здесь нет намеренно: это чужой
товарный знак. Цвета серий проверены на различимость (в том числе при
дальтонизме) на этом фоне; порядок фиксирован, модель сохраняет свой цвет.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from . import __version__  # noqa: E402
from .bench import CHECKS  # noqa: E402
from .fmt import klen, num  # noqa: E402
from .results import headline, lookup, titles  # noqa: E402
from .workloads import WORKLOADS  # noqa: E402

GREEN = "#76B900"
BG, PANEL, GRID = "#000000", "#161616", "#333333"
INK, INK2, MUTED = "#FFFFFF", "#C4C4C4", "#8C8C8C"
SERIES = ["#6ba800", "#3f8fe8", "#d95926", "#b06fd8"]
OK, BAD = "#76B900", "#ff5a4f"
W, H = 1920, 1300


def setup() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("NVIDIA Sans", "Inter", "Noto Sans") if f in have] + ["DejaVu Sans"]
    plt.rcParams.update({"font.family": fonts, "text.color": INK, "axes.unicode_minus": False})


def short(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


class Page:
    """Холст в пикселях: (0, 0) — левый верхний угол."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")

    def text(self, x, y, s, size=13, color=INK, weight="normal", ha="left", va="center"):
        # size — в пикселях, matplotlib считает в пунктах (72 на дюйм при 100 dpi)
        return self.ax.text(x, y, s, fontsize=size * 0.72, color=color, fontweight=weight, ha=ha, va=va)

    def box(self, x, y, w, h, color=PANEL):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    def panel(self, x, y, w, h, title, sub):
        self.box(x, y, w, h)
        self.box(x, y, 44, 4, GREEN)
        self.text(x + 24, y + 34, title, 19, weight="bold")
        self.text(x + 24, y + 60, sub, 13, MUTED)

    def plot(self, x, y, w, h):
        ax = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], facecolor="none")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, labelsize=9.4, colors=INK2, pad=6)
        ax.set_axisbelow(True)
        return ax


def bars(ax, groups: list[str], values: list[list], horizontal: bool, px: float) -> None:
    """Сгруппированные столбики. px — размер оси категорий в пикселях: по нему
    ограничиваем толщину столбика 24 px и держим зазор 2 px."""
    k, n = len(values), len(groups)
    slot = px / max(n, 1)
    thick = min(24.0, slot * 0.72 / k)
    top = max([v for vals in values for v in vals if v is not None] or [1])
    for s, vals in enumerate(values):
        for g, v in enumerate(vals):
            at = g + ((s - (k - 1) / 2) * (thick + 2)) / slot
            if v is None:
                continue
            (ax.barh if horizontal else ax.bar)(at, v, thick / slot, color=SERIES[s], linewidth=0)
            if horizontal:
                ax.annotate(num(v), (v, at), (6, 0), textcoords="offset points", va="center", color=INK, fontsize=9.4)
            elif thick >= 22:  # уже — подписи наедут друг на друга
                ax.annotate(num(v, 0), (at, v), (0, 5), textcoords="offset points", ha="center", color=INK, fontsize=9.4)
    if horizontal:
        ax.set(yticks=range(n), yticklabels=groups, ylim=(n - 0.5, -0.5), xlim=(0, top * 1.16), xticks=[])
    else:
        ax.set(xticks=range(n), xticklabels=groups, xlim=(-0.5, n - 0.5), ylim=(0, top * 1.14))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.yaxis.set_major_formatter(lambda v, _: num(v, 0))


def lines(ax, ticks: list[int], labels: list[str], values: list[list], digits: int | None) -> None:
    """Линии по равномерным делениям: длины промпта и число запросов растут вдвое-вчетверо."""
    ends = []
    for s, vals in enumerate(values):
        pts = [(i, v) for i, v in enumerate(vals) if v is not None]
        if not pts:
            continue
        ax.plot(*zip(*pts), color=SERIES[s], linewidth=2, marker="o", markersize=8, markeredgecolor=PANEL,
                markeredgewidth=1.6, solid_capstyle="round", clip_on=False, zorder=3 + s)
        ends.append(pts[-1])
    top = max([v for _, v in ends] + [v for vals in values for v in vals if v is not None] or [1])
    ax.set(xticks=range(len(ticks)), xticklabels=labels, xlim=(-0.25, len(ticks) - 0.6 + 0.25), ylim=(0, top * 1.14))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.yaxis.set_major_formatter(lambda v, _: num(v, 0 if v == int(v) else 1))
    # Подписываем концы линий; если они сошлись — оставляем только верхнюю и нижнюю.
    ends.sort(key=lambda p: -p[1])
    last = None
    for i, v in ends:
        if last is None or (last - v) > top * 0.075:
            early = i < len(ticks) - 1  # линия оборвалась раньше: справа от точки могут идти чужие
            ax.annotate(num(v, digits), (i, v), (0, 11) if early else (9, 0), textcoords="offset points",
                        ha="center" if early else "left", va="center", color=INK, fontsize=9.4, annotation_clip=False)
            last = v


def header(pg: Page, runs: list[dict]) -> None:
    pg.ax.add_patch(Polygon([(0, 0), (560, 0), (500, 8), (0, 8)], facecolor=GREEN, edgecolor="none"))
    pg.box(48, 44, 8, 62, GREEN)
    pg.text(76, 60, "ТЕСТ МОДЕЛЕЙ" if len(runs) > 1 else short(runs[0]["meta"]["name"], 44), 34, weight="bold")
    s = runs[0]["settings"]
    if len(runs) > 1:
        machines = {r["meta"]["machine"]["label"] for r in runs}
        where = short(machines.pop(), 44) if len(machines) == 1 else "разные машины"
        sub = f"{where}  ·  замеров: {len(runs)}"
    else:
        m = runs[0]["meta"]
        sub = "  ·  ".join(x for x in (m["machine"]["label"], m["engine"], m["date"][:16]) if x)
    pg.text(76, 95, f"{sub}  ·  режим {s['preset']}, ответ до {s['tokens']} токенов", 15, INK2)
    if len(runs) > 1:  # легенда: одна на всю страницу, модель везде одного цвета
        x = W - 48
        room = {2: 42, 3: 30}.get(len(runs), 24)
        for i, (name, machine) in reversed(list(enumerate(titles(runs)))):
            texts = [pg.text(0, 58, short(name, room), 16), pg.text(0, 82, short(machine, room + 4), 13, MUTED)]
            width = max(t.get_window_extent(pg.fig.canvas.get_renderer()).width for t in texts)
            for t in texts:
                t.set_x(x - width)
            x -= width + 24
            pg.ax.add_patch(FancyBboxPatch((x, 52), 12, 12, boxstyle="round,pad=0,rounding_size=3",
                                           facecolor=SERIES[i], edgecolor="none"))
            x -= 32


def tiles(pg: Page, runs: list[dict], y: int, h: int) -> None:
    heads = [headline(r) for r in runs]
    last = ("Токенов на джоуль", "per_watt", "ток/Дж", 2)
    if all(hd["per_watt"] is None for hd in heads):  # Mac, удалённый сервер, только процессор
        last = ("Первый токен, короткий промпт", "ttft", "с", 2)
    specs = [("Один запрос, русский текст", "prose", "ток/с", None),
             ("Все запросы вместе, максимум", "total", "ток/с", None),
             ("Чтение промпта, максимум", "prefill", "ток/с", 0),
             ("Распознать страницу скана", "scan", "с", 1),
             last]
    gap, w = 16, (W - 96 - 16 * 4) / 5
    for i, (label, key, unit, digits) in enumerate(specs):
        x = 48 + i * (w + gap)
        pg.box(x, y, w, h)
        pg.box(x, y, 4, h, GREEN)
        pg.text(x + 24, y + 28, label, 14, INK2)
        if len(runs) == 1:
            v = heads[0][key]
            t = pg.text(x + 24, y + 80, num(v, digits), 48, weight="bold")
            if v is not None:
                box = t.get_window_extent(pg.fig.canvas.get_renderer())
                pg.text(x + 34 + box.width, y + 88, unit, 16, MUTED)
            note = {"total": f"при {heads[0]['total_n']} запросах сразу" if heads[0]["total_n"] else "",
                    "prose": f"черновики приняты на {num(100 * heads[0]['draft'], 0)} %" if heads[0]["draft"] else "",
                    "scan": "" if v is not None else "модель не читает картинки"}.get(key, "")
            pg.text(x + 24, y + 124, note, 13, MUTED)
        else:
            step = (h - 50) / len(runs)
            for j, hd in enumerate(heads):
                yy = y + 48 + step * (j + 0.5)
                pg.ax.add_patch(FancyBboxPatch((x + 24, yy - 6), 12, 12, boxstyle="round,pad=0,rounding_size=3",
                                               facecolor=SERIES[j], edgecolor="none"))
                big = 30 if len(runs) == 2 else 22 if len(runs) == 3 else 18
                pg.text(x + 48, yy, num(hd[key], digits), big, weight="bold")
                pg.text(x + w - 20, yy, unit, 13, MUTED, ha="right")


def matrix(pg: Page, runs: list[dict], x: int, y: int, w: int, h: int) -> None:
    """Таблица: совместимость и ресурсы. Знак и слово, не только цвет."""
    pg.panel(x, y, w, h, "Совместимость и ресурсы", "что умеет сервер и сколько занимает")
    k = len(runs)
    cw = 92 if k > 1 else 130
    x0 = x + w - 20 - cw * k
    top = y + 84
    if k > 1:
        for j in range(k):
            pg.ax.add_patch(FancyBboxPatch((x0 + cw * (j + 0.5) - 6, top - 4), 12, 12, facecolor=SERIES[j],
                                           boxstyle="round,pad=0,rounding_size=3", edgecolor="none"))
    rows = [(label, key, None) for key, label in CHECKS]
    rows += [("Память GPU или общая, ГБ", "mem_gb", 0), ("Мощность GPU, макс., Вт", "power_max", 0),
             ("Температура GPU, макс., °C", "temp_max", 0)]
    y0 = top + (26 if k > 1 else 4)
    step = (y + h - 14 - y0) / len(rows)
    for i, (label, key, digits) in enumerate(rows):
        yy = y0 + step * (i + 0.5)
        if i:
            pg.box(x + 24, y0 + step * i, w - 44, 1, GRID)
        pg.text(x + 24, yy, label, 14 if k < 4 else 12.5, INK2)
        for j, r in enumerate(runs):
            cx = x0 + cw * (j + 0.5)
            if digits is None:
                ok = r["checks"].get(key, {}).get("ok")
                pg.ax.plot(cx - 20, yy, marker="o", markersize=7, color=OK if ok else BAD, linestyle="none")
                pg.text(cx - 6, yy, "да" if ok else "нет", 14, weight="bold")
            else:
                pg.text(cx, yy, num(headline(r)[key], digits), 14, weight="bold", ha="center")


def draw(runs: list[dict], out: Path, notes: list[str]) -> None:
    setup()
    pg = Page()
    header(pg, runs)
    tiles(pg, runs, 136, 150)

    gap, w, h = 16, (W - 96 - 32) / 3, 440
    xs = [48 + i * (w + gap) for i in range(3)]
    y1, y2 = 302, 302 + h + gap
    lens = sorted({x["target"] for r in runs for x in r["prefill"]})
    conc = sorted({x["n"] for r in runs for x in r["concurrency"]})

    def inner(x, y, left=70):
        return x + left, y + 88, w - left - 60, h - 88 - 58

    def under(x, y, s):
        pg.text(x + w / 2, y + h - 18, s, 13, MUTED, ha="center")

    pg.panel(xs[0], y1, w, h, "Генерация, один запрос", "токенов в секунду после первого токена, больше — лучше")
    box = inner(xs[0], y1, 168)
    bars(pg.plot(box[0], box[1], w - 168 - 20, h - 88 - 24), [x[1] for x in WORKLOADS],
         [[lookup(r["workloads"], "key", x[0], "tps", "value") for x in WORKLOADS] for r in runs], True, h - 112)

    pg.panel(xs[1], y1, w, h, "Чтение промпта", "токенов в секунду, больше — лучше")
    lines(pg.plot(*inner(xs[1], y1)), lens, [klen(n) for n in lens],
          [[lookup(r["prefill"], "target", n, "tps", "value") for n in lens] for r in runs], 0)
    under(xs[1], y1, "длина промпта, токенов")

    pg.panel(xs[2], y1, w, h, "До первого токена", "секунды ожидания, меньше — лучше")
    lines(pg.plot(*inner(xs[2], y1)), lens, [klen(n) for n in lens],
          [[lookup(r["prefill"], "target", n, "ttft", "value") for n in lens] for r in runs], 1)
    under(xs[2], y1, "длина промпта, токенов")

    pg.panel(xs[0], y2, w, h, "Все запросы вместе", "токенов в секунду на весь сервер, больше — лучше")
    b = (xs[0] + 70, y2 + 88, w - 94, h - 88 - 58)
    bars(pg.plot(*b), [str(n) for n in conc],
         [[lookup(r["concurrency"], "n", n, "total_tps") for n in conc] for r in runs], False, b[2])
    under(xs[0], y2, "запросов одновременно")

    pg.panel(xs[1], y2, w, h, "Скорость для одного пользователя", "токенов в секунду на запрос под нагрузкой")
    lines(pg.plot(*inner(xs[1], y2)), conc, [str(n) for n in conc],
          [[lookup(r["concurrency"], "n", n, "each_tps") for n in conc] for r in runs], None)
    under(xs[1], y2, "запросов одновременно")

    matrix(pg, runs, xs[2], y2, w, h)

    thinking = [r for r in runs if not r["checks"]["no_think"]["ok"]]
    mind = ("рассуждения выключены" if not thinking else "с рассуждениями" if len(thinking) == len(runs)
            else "рассуждения выключены не у всех моделей")
    foot = f"Замер со стороны клиента, температура 0, {mind}, кэш промптов не участвует."
    if notes:
        pg.text(48, H - 48, "Внимание: " + short("  ".join(notes), 190), 14, "#FFB020")
    pg.text(48, H - 22, foot, 13, MUTED)
    pg.text(W - 48, H - 22, f"llm-bench {__version__}", 13, MUTED, ha="right")
    pg.fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(pg.fig)
