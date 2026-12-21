"""Что за машина и чем занята: GPU NVIDIA (nvidia-smi), AMD (sysfs Linux), память.

Чего датчики не дают, остаётся пустым: мощность на Mac доступна только под root,
у чипов с общей памятью (DGX Spark, Jetson) nvidia-smi не показывает память.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

GIB = 1024 ** 3
DRM = Path("/sys/class/drm")


def run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def number(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:  # «[N/A]»
        return None


# ── память ───────────────────────────────────────────────────────────────────

class _MemStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "avail", "p_total", "p_avail", "v_total", "v_avail", "ext")]


def memory() -> tuple[float | None, float | None]:
    """(занято, всего) ОЗУ в ГиБ."""
    with contextlib.suppress(OSError, KeyError, ValueError, AttributeError):
        if sys.platform == "win32":
            m = _MemStatus(length=ctypes.sizeof(_MemStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return (m.total - m.avail) / GIB, m.total / GIB
        elif sys.platform == "darwin":
            return parse_vm_stat(run("vm_stat"), int(run("sysctl", "-n", "hw.memsize")))
        else:
            info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            total, avail = (int(info[k].split()[0]) * 1024 for k in ("MemTotal", "MemAvailable"))
            return (total - avail) / GIB, total / GIB
    return None, None


def parse_vm_stat(text: str, total: int) -> tuple[float, float]:
    page = int(text.split("page size of ")[1].split()[0])
    pages = {k.strip(): int(v.strip(" .")) for k, _, v in (x.partition(":") for x in text.splitlines()[1:]) if v.strip(" .").isdigit()}
    used = sum(pages[k] for k in ("Pages active", "Pages wired down", "Pages occupied by compressor"))
    return used * page / GIB, total / GIB


# ── видеокарты ───────────────────────────────────────────────────────────────

def nvidia_gpus(only: str | None = None) -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    out = run("nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits",
              *(["-i", only] if only else []))
    rows = [[x.strip() for x in line.split(",")] for line in out.splitlines()]
    return [dict(name=r[1], vram=(number(r[2]) or 0) / 1024 or None, driver=r[3]) for r in rows if len(r) == 4]


def amd_cards(drm: Path = DRM) -> list[Path]:
    out = []
    for dev in sorted(drm.glob("card[0-9]*/device")):
        with contextlib.suppress(OSError):
            if (dev / "vendor").read_text().strip() == "0x1002" and (dev / "gpu_busy_percent").exists():
                out.append(dev)
    return out


def read_amd(dev: Path) -> tuple:
    """(мощность Вт, температура °C, загрузка %, память ГиБ) одной карты AMD."""
    def val(*names, scale=1.0):
        for n in names:
            for f in sorted(dev.glob(n)):
                with contextlib.suppress(OSError, ValueError):
                    return float(f.read_text()) * scale
        return None
    return (val("hwmon/hwmon*/power1_average", "hwmon/hwmon*/power1_input", scale=1e-6),
            val("hwmon/hwmon*/temp1_input", scale=1e-3), val("gpu_busy_percent"), val("mem_info_vram_used", scale=1 / GIB))


def amd_gpus(drm: Path = DRM) -> list[dict]:
    out = []
    for dev in amd_cards(drm):
        name, vram = "", None
        with contextlib.suppress(OSError):
            name = (dev / "product_name").read_text().strip()
        with contextlib.suppress(OSError, ValueError):
            vram = int((dev / "mem_info_vram_total").read_text()) / GIB
        out.append(dict(name=name or "AMD GPU", vram=vram, driver=""))
    return out


def cpu_name() -> str:
    if sys.platform == "darwin":
        return run("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def machine_info(gpus: str | None = None) -> dict:
    """Описание машины для отчёта. Имя хоста и пользователя не собираем."""
    cards = nvidia_gpus(gpus) or amd_gpus()
    ram = memory()[1]
    if cards:
        name = cards[0]["name"]
        vram = cards[0]["vram"]
        size = f"{'по ' if len(cards) > 1 else ''}{vram:.0f} ГБ" if vram else f"общая память {ram:.0f} ГБ" if ram else ""
        label = (f"{len(cards)}× " if len(cards) > 1 else "") + name + (f", {size}" if size else "")
    else:
        label = cpu_name() + (f", {ram:.0f} ГБ" if ram else "")
    return dict(label=label, gpus=cards, cpu=cpu_name(), cores=os.cpu_count(), ram_gb=ram and round(ram, 1),
                os=f"{platform.system()} {platform.release()} {platform.machine()}")


# ── датчики во время замера ──────────────────────────────────────────────────

def combine(cards: list[tuple]) -> tuple:
    """Несколько карт → одна строка: мощность и память суммой, температура — максимум, загрузка — средняя."""
    def col(i, fn):
        v = [c[i] for c in cards if c[i] is not None]
        return fn(v) if v else None
    return col(0, sum), col(1, max), col(2, lambda v: sum(v) / len(v)), col(3, sum)


class Sampler:
    """Снимает датчики раз в 0,5 с. enabled=False — сервер на другой машине."""

    def __init__(self, enabled: bool = True, gpus: str | None = None):
        self.rows: list[tuple] = []
        self.cards: dict[str, tuple] = {}
        self.proc = None
        self.stop = threading.Event()
        self.amd: list[Path] = []
        if not enabled:
            return
        if shutil.which("nvidia-smi"):
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,power.draw,temperature.gpu,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-lms", "500", *(["-i", gpus] if gpus else [])],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._read_nvidia, daemon=True).start()
        else:
            self.amd = amd_cards()
        threading.Thread(target=self._poll, daemon=True).start()

    def _read_nvidia(self):
        for line in self.proc.stdout:
            self.feed(line)

    def feed(self, line: str) -> None:
        idx, *vals = [x.strip() for x in line.split(",")]
        if len(vals) == 4:
            p, t, u, m = map(number, vals)
            self.cards[idx] = (p, t, u, m / 1024 if m is not None else None)

    def _poll(self):
        while not self.stop.wait(0.5):
            cards = [read_amd(d) for d in self.amd] or list(self.cards.values())
            self.rows.append((time.perf_counter(), *combine(cards), memory()[0]))

    def stats(self, start: float, end: float) -> dict:
        rows = [r for r in self.rows if start <= r[0] <= end]

        def col(i, fn):
            v = [r[i] for r in rows if r[i] is not None]
            return round(fn(v), 1) if v else None

        def mean(v):
            return sum(v) / len(v)
        return dict(power=col(1, mean), power_max=col(1, max), temp_max=col(2, max), util=col(3, mean),
                    vram_gb=col(4, max), ram_gb=col(5, max))

    def close(self):
        self.stop.set()
        if self.proc:
            self.proc.terminate()
            self.proc.wait(5)
