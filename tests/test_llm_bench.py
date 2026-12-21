"""Тесты без сети и видеокарты:  python -m unittest discover -s tests"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from fake_server import FakeServer  # noqa: E402

from llm_bench import BenchError, cli, discover, machine, results, workloads  # noqa: E402
from llm_bench.client import Server  # noqa: E402

FAST = ["--tokens", "80", "--repeats", "1", "--prompts", "1000,4000", "--conc", "1,6"]


def run_cli(*argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.main([str(a) for a in argv])
    return out.getvalue()


def bench(server: FakeServer, folder, *extra) -> dict:
    run_cli("run", "--url", server.url, "--out", folder, *FAST, *extra)
    return json.loads(max(Path(folder).glob("*.json"), key=lambda f: f.stat().st_mtime_ns).read_text("utf-8"))


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class Speed(Folder):
    def test_known_speed_is_measured(self):
        with FakeServer("vllm", decode=100, prefill=10000, cap=300) as s:
            r = bench(s, self.dir)
        for w in r["workloads"]:
            self.assertAlmostEqual(w["tps"]["value"], 100, delta=12, msg=w["key"])
        self.assertAlmostEqual(r["prefill"][1]["tps"]["value"], 10000, delta=2000)
        one, six = r["concurrency"]
        self.assertAlmostEqual(one["each_tps"], 100, delta=12)
        self.assertAlmostEqual(six["total_tps"], 300, delta=60)
        self.assertAlmostEqual(r["draft"], 0.6, delta=0.01)
        self.assertTrue(all(c["ok"] for c in r["checks"].values()), r["checks"])
        self.assertEqual(r["errors"], [])
        self.assertEqual(r["meta"]["name"], "qwen4-35b-a3b-nvfp4")  # каталог весов, а не имя qwen4
        self.assertEqual(r["meta"]["engine"], "vLLM 0.36.0")
        self.assertNotIn(s.url, json.dumps(r))

    def test_slow_points_are_skipped(self):
        with FakeServer("vllm", prefill=2000) as s:
            r = bench(s, self.dir, "--limit", "1", "--prompts", "1000,4000")
        self.assertEqual([x["target"] for x in r["prefill"]], [1000])


class Engines(Folder):
    def test_llama_cpp(self):
        with FakeServer("llama.cpp", vision=False, schema=False) as s:
            r = bench(s, self.dir, "--prompts", "1000,16000")
        self.assertEqual(r["meta"]["name"], "gemma-Q4_K_M")  # без пути и .gguf
        self.assertNotIn("/home/user", json.dumps(r))
        self.assertEqual(r["meta"]["context"], 8192)
        self.assertEqual([x["target"] for x in r["prefill"]], [1000])  # 16000 не влезает в контекст
        self.assertEqual(r["draft"], 0.7)
        self.assertFalse(r["checks"]["vision"]["ok"])
        self.assertFalse(r["checks"]["json_schema"]["ok"])
        self.assertIsNone(r["scan"])

    def test_ollama_takes_loaded_model_and_notices_cut_prompt(self):
        with FakeServer("ollama", thinking="effort", num_ctx=2048) as s:
            r = bench(s, self.dir)
        self.assertEqual(r["meta"]["name"], "qwen3:8b")
        self.assertEqual(r["meta"]["request_extra"], {"reasoning_effort": "none"})
        self.assertEqual([x["target"] for x in r["prefill"]], [1000])
        self.assertIn("2048", r["errors"][0])

    def test_nothing_or_too_much_loaded(self):
        for engine, loaded, text in (("ollama", 0, "не загружена"), ("lmstudio", 2, "несколько моделей")):
            with FakeServer(engine, loaded=loaded) as s, self.assertRaisesRegex(BenchError, text):
                discover.pick(None, s.url, None, 5)

    def test_reasoning_that_cannot_be_disabled(self):
        with FakeServer("lmstudio", thinking="always") as s:
            r = bench(s, self.dir)
        self.assertFalse(r["checks"]["no_think"]["ok"])
        self.assertGreater(r["workloads"][0]["tps"]["value"], 0)


class Discovery(unittest.TestCase):
    def test_finds_running_server_and_locked_one(self):
        with FakeServer("vllm") as a, FakeServer("vllm", key="secret") as b:
            ports = [a.server_address[1], b.server_address[1], 1]
            found, locked = discover.find_servers(ports=ports, docker=False)
            self.assertEqual([f["url"] for f in found], [a.url])
            self.assertEqual([m["id"] for m in found[0]["loaded"]], ["qwen4"])  # без LoRA-адаптера
            self.assertEqual(locked, [b.url])
            self.assertEqual(Server(b.url, "secret").models()[0]["id"], "qwen4")

    def test_containers(self):
        def box(image, exposed, ports=None, ip="172.18.0.5"):
            return {"Config": {"Image": image, "ExposedPorts": {p: {} for p in exposed}, "Cmd": None},
                    "NetworkSettings": {"Ports": ports or {}, "Networks": {"net": {"IPAddress": ip}}}}
        self.assertEqual(discover.container_urls(box("my/vllm", ["8000/tcp"])), ["http://172.18.0.5:8000/v1"])
        self.assertEqual(discover.container_urls(box("vllm", ["8000/tcp"], {"8000/tcp": [{"HostPort": "9000"}]})),
                         ["http://127.0.0.1:9000/v1"])
        self.assertEqual(discover.container_urls(box("postgres:17", ["5432/tcp"])), [])

    def test_several_servers_ask_to_choose(self):
        two = [dict(url=f"http://127.0.0.1:{p}/v1", engine="vLLM", loaded=[dict(id="m")]) for p in (1, 2)]
        with mock.patch.object(discover, "find_servers", return_value=(two, [])), \
                self.assertRaisesRegex(BenchError, "--url http://127.0.0.1:2/v1"):
            discover.pick(None, None, None, 5)

    def test_local_or_remote(self):
        self.assertTrue(discover.is_local("127.0.0.1"))
        with mock.patch.object(discover, "docker_containers", return_value=[]):
            self.assertFalse(discover.is_local("192.0.2.10"))

    def test_url_forms(self):
        self.assertEqual(Server("host:8000").url, "http://host:8000/v1")
        self.assertEqual(Server("https://x.example/api/v1/").root, "https://x.example/api")


class Machine(Folder):
    def test_describes_this_machine(self):
        info = machine.machine_info()
        self.assertTrue(info["label"])
        used, total = machine.memory()
        self.assertGreater(total, used)
        self.assertGreater(used, 0)

    def test_two_nvidia_cards_are_summed(self):
        s = machine.Sampler(enabled=False)
        s.feed("0, 300.5, 70, 90, 20480")
        s.feed("1, 299.5, 75, 100, 10240")
        self.assertEqual(machine.combine(list(s.cards.values())), (600.0, 75.0, 95.0, 30.0))

    def test_unified_memory_gives_na(self):
        s = machine.Sampler(enabled=False)
        s.feed("0, 41.2, 63, 96, [N/A]")
        self.assertEqual(machine.combine(list(s.cards.values())), (41.2, 63.0, 96.0, None))

    def test_amd_sysfs(self):
        dev = self.dir / "card1" / "device"
        (dev / "hwmon" / "hwmon3").mkdir(parents=True)
        for name, text in {"vendor": "0x1002\n", "gpu_busy_percent": "97\n", "mem_info_vram_used": str(8 << 30),
                           "mem_info_vram_total": str(24 << 30), "hwmon/hwmon3/power1_average": "215000000\n",
                           "hwmon/hwmon3/temp1_input": "66000\n"}.items():
            (dev / name).write_text(text)
        intel = self.dir / "card0" / "device"
        intel.mkdir(parents=True)
        (intel / "vendor").write_text("0x8086\n")
        self.assertEqual([round(x, 3) for x in machine.read_amd(machine.amd_cards(self.dir)[0])], [215, 66, 97, 8])
        self.assertEqual(machine.amd_gpus(self.dir), [dict(name="AMD GPU", vram=24, driver="")])

    def test_mac_memory(self):
        text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\nPages active: 65536.\n"
                "Pages wired down: 65536.\nPages occupied by compressor: 0.\n")
        self.assertEqual(machine.parse_vm_stat(text, 64 << 30), (2.0, 64.0))


class Reports(Folder):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d, FakeServer("vllm") as s:
            cls.base = bench(s, d)

    def save(self, name, machine_label="GPU A", date="2026-12-21 10:00:00", **settings):
        r = copy.deepcopy(self.base)
        r["meta"].update(name=name, machine=dict(label=machine_label), date=date)
        r["settings"].update(settings)
        f = self.dir / f"{len(list(self.dir.glob('*.json')))}.json"
        f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        return f

    def test_report_takes_latest_run_of_each_model(self):
        self.save("fp8", date="2026-12-21 09:00:00")
        new = self.save("fp8", date="2026-12-21 11:00:00")
        other = self.save("nvfp4", date="2026-12-21 12:00:00")
        self.save("old", date="2026-12-20 12:00:00", tokens=999)
        self.assertEqual(results.latest_runs(self.dir), ([new, other], ["old"]))

    def test_labels_show_what_differs(self):
        def lab(*pairs):
            return results.labels([dict(meta=dict(name=n, machine=dict(label=m))) for n, m in pairs])
        self.assertEqual(lab(("a", "X"), ("b", "X")), ["a", "b"])
        self.assertEqual(lab(("a", "X"), ("a", "Y")), ["X", "Y"])
        self.assertEqual(lab(("a", "X"), ("b", "Y")), ["a · X", "b · Y"])

    def test_same_model_on_different_machines(self):
        self.save("m", "RTX 4090")
        self.save("m", "DGX Spark", "2026-12-21 11:00:00")
        text = run_cli("report", self.dir, "-o", self.dir / "x.png")
        self.assertRegex(text, r"ИТОГ\s+RTX 4090\s+DGX Spark")
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.assertIn("matplotlib", text)
        else:
            self.assertTrue((self.dir / "x.png").read_bytes().startswith(b"\x89PNG"))

    def test_names_and_bad_files(self):
        f = self.save("m")
        self.assertRegex(run_cli("report", f, "--names", "Моя модель", "-o", self.dir / "x.png"), r"ИТОГ\s+Моя модель")
        bad = self.dir / "bad.json"
        bad.write_text("{}")
        with self.assertRaises(SystemExit) as e:
            run_cli("report", bad)
        self.assertIn("не результат", str(e.exception))


class Scan(unittest.TestCase):
    def test_every_scan_is_a_new_valid_png(self):
        a, b = workloads.scan_png(), workloads.scan_png()
        self.assertNotEqual(a, b)
        self.assertEqual(a[:8], b"\x89PNG\r\n\x1a\n")
        self.assertTrue(re.search(rb"IEND.{4}$", a, re.S))


if __name__ == "__main__":
    unittest.main()
