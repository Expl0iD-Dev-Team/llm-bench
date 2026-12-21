"""Найти сервер, который запущен сейчас, и понять, что за модель на нём работает.

Ищем на обычных портах localhost и в контейнерах docker: порт контейнера может
быть не опубликован, но с хоста Linux он доступен по IP. К контейнерам, которые
не похожи на сервер моделей (базы данных и т. п.), не обращаемся.
"""
from __future__ import annotations

import json
import re
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import BenchError
from .client import Server

PORTS = [8000, 8001, 8080, 8081, 8085, 8888, 30000, 11434, 1234, 5000]
ENGINE_WORDS = re.compile(r"vllm|sglang|llama|ollama|tabby|tensorrt|trtllm|triton|text-generation|nibbler|lmdeploy|mlx")
OWNERS = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp", "library": "Ollama",
          "organization_owner": "LM Studio"}


def docker_containers() -> list[dict]:
    def docker(*cmd):
        return subprocess.run(["docker", *cmd], check=True, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=15).stdout
    try:
        ids = docker("ps", "-q").split()
        return json.loads(docker("inspect", *ids)) if ids else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def container_ips(c: dict) -> list[str]:
    nets = (c.get("NetworkSettings") or {}).get("Networks") or {}
    return [n["IPAddress"] for n in nets.values() if n and n.get("IPAddress")]


def container_urls(c: dict) -> list[str]:
    """Адреса API в контейнере: опубликованный порт — через localhost, остальные — по IP."""
    cfg = c.get("Config") or {}
    engine = ENGINE_WORDS.search(" ".join([cfg.get("Image") or "", *(cfg.get("Cmd") or [])]).lower())
    published = (c.get("NetworkSettings") or {}).get("Ports") or {}
    out = []
    for spec in {**(cfg.get("ExposedPorts") or {}), **published}:
        port, _, proto = spec.partition("/")
        if proto != "tcp" or not (engine or int(port) in PORTS):
            continue
        hosts = [b["HostPort"] for b in published.get(spec) or [] if b.get("HostPort")]
        out += [f"http://127.0.0.1:{hosts[0]}/v1"] if hosts else [f"http://{ip}:{port}/v1" for ip in container_ips(c)[:1]]
    return out


def find_servers(key: str | None = None, ports: list[int] | None = None, docker: bool = True) -> tuple[list[dict], list[str]]:
    """([{url, engine, loaded}], [адреса, где нужен ключ])."""
    urls = [f"http://127.0.0.1:{p}/v1" for p in (PORTS if ports is None else ports)]
    for c in docker_containers() if docker else []:
        urls += container_urls(c)
    urls = list(dict.fromkeys(urls))

    def probe(url):
        srv = Server(url, key)
        try:
            models = srv.models(timeout=2)
        except BenchError as e:
            return url if "нужен ключ" in str(e) else None
        return dict(url=url, **describe(srv, models)) if models else None
    with ThreadPoolExecutor(16) as pool:
        got = [x for x in pool.map(probe, urls) if x]
    return [x for x in got if isinstance(x, dict)], [x for x in got if isinstance(x, str)]


def describe(srv: Server, models: list[dict]) -> dict:
    """Движок с версией и модели, которые загружены прямо сейчас."""
    owner = str(models[0].get("owned_by") or "") if models else ""
    engine = OWNERS.get(owner, "")
    loaded = [dict(id=m["id"], context=m.get("max_model_len"), root=m.get("root")) for m in models
              if not m.get("parent")]  # у vLLM с parent приходят LoRA-адаптеры
    version = ""
    if engine == "vLLM":
        version = srv.get_json("/version").get("version") or ""
    elif engine == "SGLang":
        version = srv.get_json("/get_server_info").get("version") or ""
    elif engine == "llama.cpp":
        props = srv.get_json("/props")
        version = props.get("build_info") or ""
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        for m in loaded:
            m["context"] = m["context"] or n_ctx
    elif engine == "Ollama":  # /v1/models — всё скачанное, загруженное сейчас — в /api/ps
        version = srv.get_json("/api/version").get("version") or ""
        ps = {m.get("name"): m for m in srv.get_json("/api/ps").get("models") or []}
        loaded = [dict(id=n, context=m.get("context_length"), root=None) for n, m in ps.items()] or \
                 (loaded if len(loaded) == 1 else [])
    elif engine == "LM Studio":
        rows = srv.get_json("/api/v0/models").get("data") or []
        if rows:
            loaded = [dict(id=m["id"], context=m.get("loaded_context_length"), root=None) for m in rows
                      if m.get("state") == "loaded" and m.get("type") != "embeddings"]
    return dict(engine=" ".join(x for x in (engine or owner, version) if x), loaded=loaded)


def pick(key: str | None, url: str | None, model: str | None, timeout: float) -> tuple[Server, dict, bool]:
    """Сервер и модель для замера. Третье значение — сервер на этой машине."""
    if url:
        srv = Server(url, key, timeout)
        models = srv.models()
        info = describe(srv, models)
        local = is_local(srv.host)
    else:
        found, locked = find_servers(key)
        if not found:
            hint = f" Есть адреса, где нужен ключ: {', '.join(locked)}." if locked else ""
            raise BenchError(f"работающий сервер с API OpenAI не найден.{hint} Укажите адрес: --url http://хост:порт/v1")
        if len(found) > 1:
            rows = "\n".join(f"  --url {f['url']:<34} {f['engine']}  {', '.join(m['id'] for m in f['loaded'])}" for f in found)
            raise BenchError("запущено несколько серверов, выберите один:\n" + rows)
        srv, info, local = Server(found[0]["url"], key, timeout), found[0], True
        models = srv.models()
    ids = [m["id"] for m in models]
    if model:
        if model not in ids:
            raise BenchError(f"модели {model} на сервере нет, есть: {', '.join(ids)}")
        chosen = next((m for m in info["loaded"] if m["id"] == model), dict(id=model, context=None, root=None))
    elif len(info["loaded"]) == 1:
        chosen = info["loaded"][0]
    else:
        names = [m["id"] for m in info["loaded"]] or ids
        why = "загружено несколько моделей" if info["loaded"] else "ни одна модель сейчас не загружена"
        raise BenchError(f"{why}, выберите через --model: {', '.join(names) or 'список пуст'}")
    srv.model = chosen["id"]
    return srv, dict(engine=info["engine"], context=chosen["context"], name=nice_name(chosen["root"] or chosen["id"])), local


def nice_name(s: str) -> str:
    """Имя для графика: последняя часть пути или репозитория, без .gguf. Заодно в
    результат не попадают каталоги пользователя."""
    s = re.split(r"[\\/]", s.rstrip("\\/"))[-1]
    return re.sub(r"\.gguf$", "", s, flags=re.I) or "model"


def is_local(host: str) -> bool:
    """Сервер на этой машине? Тогда её датчики относятся к замеру."""
    try:
        ip = socket.gethostbyname(host)
    except OSError:
        return False
    if ip.startswith("127."):
        return True
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((ip, 9))  # UDP: пакетов не шлёт, только выбирает исходящий адрес
            if s.getsockname()[0] == ip:
                return True
        except OSError:
            pass
    return any(ip in container_ips(c) for c in docker_containers())
