# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.34"]
# ///
"""Delphyn: the Flipper One Assistant models on your own computer (preview app).

Installs and runs everything needed to chat with the Delphyn models on a PC or Mac: the
llama.cpp engine for this computer, the GGUF models you pick, and the knowledge base the models
search (RAG). Then it opens a chat window.

  delphyn setup      choose models, install the engine, models and knowledge base
  delphyn start      check everything is installed (fix what's missing), start, open the chat window
  delphyn stop       stop a running Delphyn (Ctrl+C in its terminal does the same)
  delphyn check      look for newer models, engine, knowledge base or app (changes nothing)
  delphyn update     install what `check` found (asks first; never removes a working model unasked)
  delphyn models     add or remove models
  delphyn login      log in to Hugging Face (for gated knowledge datasets)
  delphyn status     what is installed

Only the knowledge tool works in this preview: every other tool the models were trained with
answers "not implemented yet", and the model tells you so.

Everything lives in one folder: ~/.delphyn (Windows: %LOCALAPPDATA%\\Delphyn), or $DELPHYN_HOME.
Delete that folder to uninstall.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import html
import io
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_VERSION = "0.1.0"
MANIFEST_URL = "https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/manifest.json"
IS_WIN, IS_MAC = sys.platform == "win32", sys.platform == "darwin"
MACHINE = platform.machine().lower()
ARCH = "arm64" if MACHINE in ("arm64", "aarch64") else "x64" if MACHINE in ("x86_64", "amd64") else MACHINE


def default_home():
    if os.environ.get("DELPHYN_HOME"):
        return Path(os.environ["DELPHYN_HOME"]).expanduser()
    if IS_WIN:
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Delphyn"
    return Path.home() / ".delphyn"


HOME = default_home()
MODELS, ENGINE, KB, LOGS = HOME / "models", HOME / "engine", HOME / "knowledge", HOME / "logs"
STATE_FILE, RUN_FILE = HOME / "state.json", HOME / "run.json"
WARN_GATED = ("please accept the terms for these datasets and login with HuggingFace to finish downloading "
              "the datasets for the RAG")


# ── small helpers ─────────────────────────────────────────────────────────────────────────────

def say(msg="", end="\n"):
    print(msg, end=end, flush=True)


def ask(prompt, default=""):
    try:
        ans = input(prompt).strip()
    except EOFError:
        ans = ""
    return ans or default


def yes(prompt, default=True):
    a = ask(f"{prompt} [{'Y/n' if default else 'y/N'}] ").lower()
    return default if not a else a.startswith("y")


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def state():
    return load_json(STATE_FILE, {"models": {}, "engine": {}, "knowledge": {}})


def save_state(st):
    save_json(STATE_FILE, st)


def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": f"delphyn/{APP_VERSION}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download(url, dest, label=""):
    """Resumable-enough download with a progress line (engine archives, zips)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": f"delphyn/{APP_VERSION}"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total, got, last = int(r.headers.get("Content-Length") or 0), 0, 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if time.time() - last > 0.5:
                last = time.time()
                pct = f" {got * 100 // total}%" if total else ""
                say(f"\r  {label} {human(got)}{pct}   ", end="")
    say(f"\r  {label} {human(got)} done        ")
    tmp.replace(dest)
    return dest


def total_ram():
    try:
        if IS_WIN:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                            ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
            m = MS()
            m.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total
        if IS_MAC:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) * 1024
    except Exception:  # noqa: BLE001
        pass
    return 0


# ── manifest and the app's own version ────────────────────────────────────────────────────────

_MANIFEST = None


def manifest(refresh=False):
    """The release manifest: from the code repo, falling back to the last copy (offline use)."""
    global _MANIFEST
    if _MANIFEST and not refresh:
        return _MANIFEST
    src = os.environ.get("DELPHYN_MANIFEST", MANIFEST_URL)
    cache = HOME / "manifest.json"
    try:
        data = Path(src).read_bytes() if Path(src).exists() else http_get(src, timeout=20)
        _MANIFEST = json.loads(data)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    except Exception as e:  # noqa: BLE001
        if not cache.exists():
            sys.exit(f"Can't reach the release manifest ({e}). Check your internet connection and try again.")
        say(f"(offline: using the last known release info from {cache})")
        _MANIFEST = json.loads(cache.read_text())
    return _MANIFEST


def vtuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", str(v)))


def check_app_version(offer=True):
    newer = manifest().get("app_version", APP_VERSION)
    if vtuple(newer) <= vtuple(APP_VERSION):
        return False
    say(f"A newer Delphyn app is available ({APP_VERSION} -> {newer}).")
    if offer and yes("Update the app now?"):
        url = manifest()["app_files"]["delphyn.py"]
        target = Path(__file__).resolve()
        target.write_bytes(http_get(url))
        say("App updated. Run the command again to use the new version.")
        sys.exit(0)
    return True


# ── the engine (llama.cpp) ────────────────────────────────────────────────────────────────────

def has_nvidia():
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True).returncode == 0


def has_vulkan():
    if IS_WIN:
        return (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll").exists()
    if IS_MAC:
        return False
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
        if "libvulkan.so.1" in out:
            return True
    except OSError:
        pass
    return any(Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/libvulkan.so.1",
                                          "/usr/lib64/libvulkan.so.1", "/usr/lib/aarch64-linux-gnu/libvulkan.so.1"))


def engine_variants():
    """Release assets to try, best first. Each: (variant, [asset names]); CPU last as the fallback.
    DELPHYN_ENGINE=cpu|vulkan|cuda|metal forces one."""
    out = _engine_variants()
    force = os.environ.get("DELPHYN_ENGINE", "").lower()
    return [v for v in out if v[0] == force] or out if force else out


def _engine_variants():
    b = manifest()["engine"]["llama_cpp_build"]
    if IS_MAC:
        return [("metal" if ARCH == "arm64" else "cpu", [f"llama-{b}-bin-macos-{ARCH}.tar.gz"])]
    out = []
    if IS_WIN:
        if has_nvidia():
            cu = "13.5" if ARCH == "arm64" else "12.4"
            out.append(("cuda", [f"llama-{b}-bin-win-cuda-{cu}-{ARCH}.zip", f"cudart-llama-bin-win-cuda-{cu}-{ARCH}.zip"]))
        if has_vulkan():
            out.append(("vulkan", [f"llama-{b}-bin-win-vulkan-{ARCH}.zip"]))
        out.append(("cpu", [f"llama-{b}-bin-win-cpu-{ARCH}.zip"]))
        return out
    if has_nvidia():
        cu = "13.5" if ARCH == "arm64" else "12.8"
        out.append(("cuda", [f"llama-{b}-bin-ubuntu-cuda-{cu}-{ARCH}.tar.gz",
                             f"cudart-llama-{b}-bin-ubuntu-cuda-{cu}-{ARCH}.tar.gz"]))
    if has_vulkan():
        out.append(("vulkan", [f"llama-{b}-bin-ubuntu-vulkan-{ARCH}.tar.gz"]))
    out.append(("cpu", [f"llama-{b}-bin-ubuntu-{ARCH}.tar.gz"]))
    return out


def extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if str(archive).endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)


def find_server(d):
    name = "llama-server.exe" if IS_WIN else "llama-server"
    hits = sorted(Path(d).rglob(name), key=lambda p: len(p.parts))
    return hits[0] if hits else None


def engine_works(server):
    try:
        r = subprocess.run([str(server), "--version"], capture_output=True, text=True, timeout=60,
                           cwd=str(server.parent))
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_engine(variant=None, force=False):
    """Install the llama.cpp release build for this computer. Returns the engine record."""
    st = state()
    m = manifest()["engine"]
    rec = st["engine"].get("llama.cpp")
    variant = variant or os.environ.get("DELPHYN_ENGINE", "").lower() or None
    if rec and not force and rec.get("build") == m["llama_cpp_build"] and Path(rec["server"]).exists() \
            and (variant is None or rec["variant"] == variant):
        return rec
    for var, assets in engine_variants():
        if variant and var != variant:
            continue
        d = ENGINE / f"llama.cpp-{m['llama_cpp_build']}-{var}"
        server = find_server(d) if d.exists() else None
        if not server:
            say(f"Installing the llama.cpp engine ({var}, build {m['llama_cpp_build']})...")
            try:
                for a in assets:
                    arc = download(m["releases"].format(build=m["llama_cpp_build"], asset=a), ENGINE / "downloads" / a, a)
                    extract(arc, d)
                    arc.unlink()
            except Exception as e:  # noqa: BLE001
                say(f"  couldn't download the {var} build ({e}); trying the next option")
                continue
            server = find_server(d)
            if server and not IS_WIN:
                for f in server.parent.iterdir():
                    if f.is_file() and not f.suffix:
                        f.chmod(f.stat().st_mode | 0o111)
        if server and engine_works(server):
            rec = {"build": m["llama_cpp_build"], "variant": var, "server": str(server), "gpu": var != "cpu"}
            st["engine"]["llama.cpp"] = rec
            save_state(st)
            say(f"Engine ready: llama.cpp {m['llama_cpp_build']} ({var}).")
            return rec
        say(f"  the {var} build doesn't run on this computer; trying the next option")
    sys.exit("Couldn't install a working llama.cpp engine for this computer.")


# Dory-based models need an architecture no llama.cpp release supports yet (ggml-org/llama.cpp#30306).
# On Linux and macOS the app builds that change from source, pinned to the exact commit the Delphyn
# GGUFs were made with (once, ~10-20 min). On Windows they are unavailable until a llama.cpp release
# supports Dory: then the manifest names that build (engine.dory.supported_from_build) and every app
# switches to the release engine on its next start.
DORY_NYI = "unavailable for inference"


def dory_supported():
    sup = manifest()["engine"].get("dory", {}).get("supported_from_build")
    return bool(sup) and vtuple(manifest()["engine"]["llama_cpp_build"]) >= vtuple(sup)


def usable(entry):
    return entry["engine"] != "dory" or dory_supported() or not IS_WIN


def dory_loops(n=None):
    lp = manifest()["engine"].get("dory", {}).get("loops", {"min": 1, "max": 4, "default": 2})
    n = n or state().get("dory_loops") or lp["default"]
    return max(lp["min"], min(lp["max"], int(n)))


def dory_engine(build=True):
    """Engine record for Dory models (building it if needed and allowed), or None."""
    if dory_supported():
        return install_engine()
    if IS_WIN:
        return None
    src = manifest()["engine"]["dory"]["source"]
    rec = state()["engine"].get("dory")
    if rec and rec.get("sha") == src["sha"] and Path(rec["server"]).exists():
        return rec
    return build_dory_engine(src) if build else None


def build_tools():
    """(cmake command or None, have a C/C++ compiler). cmake comes from PyPI via uv if the system has none."""
    compiler = any(shutil.which(c) for c in ("c++", "g++", "clang++"))
    if shutil.which("cmake"):
        return [shutil.which("cmake")], compiler
    uv = os.environ.get("UV") or shutil.which("uv") or str(HOME / "bin" / "uv")
    if Path(uv).exists():
        return [uv, "tool", "run", "--quiet", "--from", "cmake", "cmake"], compiler
    return None, compiler


def offer_compiler():
    if IS_MAC:
        say("Building the Dory engine needs Apple's command line tools (the compiler); a system dialog installs them.")
        if yes("Open that installer now?"):
            subprocess.run(["xcode-select", "--install"])
            say("When it has finished, run `delphyn start` again.")
        return False
    for pm, cmd in (("apt-get", "sudo apt-get install -y build-essential"), ("dnf", "sudo dnf install -y gcc-c++ make"),
                    ("pacman", "sudo pacman -S --needed --noconfirm base-devel"),
                    ("zypper", "sudo zypper install -y gcc-c++ make")):
        if shutil.which(pm):
            say(f"Building the Dory engine needs a C/C++ compiler. This installs one: {cmd}")
            if yes("Install it now (asks for your password)?"):
                return subprocess.run(cmd, shell=True).returncode == 0
            return False
    say("Building the Dory engine needs a C/C++ compiler (gcc or clang): install one, then run `delphyn start`.")
    return False


def dory_gpu_flags():
    """GPU backends the build can use here, best first; the CPU build is always the last option."""
    out = []
    if os.environ.get("DELPHYN_ENGINE", "").lower() == "cpu":
        return [("cpu", ["-DGGML_METAL=OFF"] if IS_MAC else [])]
    if IS_MAC:
        return [("metal", ["-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON"])]
    if shutil.which("nvcc") and has_nvidia():
        out.append(("cuda", ["-DGGML_CUDA=ON"]))
    if shutil.which("glslc") and any(Path(p).exists() for p in ("/usr/include/vulkan/vulkan.h",
                                                               "/usr/local/include/vulkan/vulkan.h")):
        out.append(("vulkan", ["-DGGML_VULKAN=ON"]))
    return out + [("cpu", [])]


def build_dory_engine(src):
    say("\nDory-based models run on a llama.cpp change that isn't released yet, so it is built on this computer "
        "(once; about 10-20 minutes).")
    cmake, compiler = build_tools()
    if not compiler and not offer_compiler():
        return None
    cmake, compiler = build_tools()
    if not cmake or not compiler:
        say("Couldn't find the build tools; Dory models stay unavailable for now.")
        return None
    root = ENGINE / f"dory-{src['sha'][:10]}"
    tree = root / "src"
    if not (tree / "CMakeLists.txt").exists():
        arc = download(f"https://codeload.github.com/{src['repo']}/zip/{src['sha']}",
                       ENGINE / "downloads" / f"dory-{src['sha'][:10]}.zip", "llama.cpp (Dory) source")
        tmp = root / "unpack"
        shutil.rmtree(tmp, ignore_errors=True)
        extract(arc, tmp)
        arc.unlink()
        shutil.rmtree(tree, ignore_errors=True)
        next(tmp.iterdir()).rename(tree)
        shutil.rmtree(tmp, ignore_errors=True)
    base = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_CURL=OFF"]
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = str(max(1, (os.cpu_count() or 2) - 1))
    for variant, flags in dory_gpu_flags():
        build = root / f"build-{variant}"
        log = LOGS / f"dory-build-{variant}.log"
        say(f"  building ({variant}; log: {log})...")
        with open(log, "w") as lf:
            ok = (subprocess.run(cmake + ["-S", str(tree), "-B", str(build)] + base + flags,
                                 stdout=lf, stderr=lf).returncode == 0
                  and subprocess.run(cmake + ["--build", str(build), "--config", "Release", "-j", jobs,
                                              "--target", "llama-server"], stdout=lf, stderr=lf).returncode == 0)
        server = find_server(build) if ok else None
        if server and engine_works(server):
            rec = {"build": f"dory-{src['sha'][:10]}", "sha": src["sha"], "variant": variant,
                   "server": str(server), "gpu": variant != "cpu"}
            st = state()
            st["engine"]["dory"] = rec
            save_state(st)
            say(f"  Dory engine ready ({variant}).")
            return rec
        say(f"  the {variant} build didn't work" + ("; trying the next option" if variant != "cpu" else ""))
    say("Couldn't build the Dory engine; Dory models stay unavailable for now.")
    return None


# ── models ────────────────────────────────────────────────────────────────────────────────────

def hf_api():
    from huggingface_hub import HfApi
    return HfApi()


_REMOTE = {}


def remote_file(entry):
    """Newest released GGUF for a model entry: {file, version, sha256, size} or None (not released yet)."""
    key = (entry["repo"], entry["file_regex"])
    if key in _REMOTE:
        return _REMOTE[key]
    rx = re.compile(entry["file_regex"])
    best = None
    try:
        info = hf_api().model_info(entry["repo"], files_metadata=True)
        for s in info.siblings:
            mt = rx.match(s.rfilename)
            if mt and (best is None or vtuple(mt.group(1)) > vtuple(best["version"])):
                best = {"file": s.rfilename, "version": "v" + mt.group(1), "size": s.size or 0,
                        "sha256": s.lfs.sha256 if s.lfs else None, "revision": info.sha}
                # Split GGUF (files over the Hub's 50 GB limit): the pattern matches part 1; every part is
                # downloaded and llama.cpp loads them all from part 1.
                sp = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", s.rfilename)
                if sp:
                    names = [f"{sp.group(1)}-{i:05d}-of-{sp.group(2)}.gguf" for i in range(1, int(sp.group(2)) + 1)]
                    by = {x.rfilename: x for x in info.siblings}
                    if all(n in by for n in names):
                        best["parts"] = names
                        best["size"] = sum(by[n].size or 0 for n in names)
                    else:
                        best = None  # an upload in progress: not complete yet
    except Exception as e:  # noqa: BLE001
        best = {"error": str(e).splitlines()[0][:160]}
    _REMOTE[key] = best
    return best


def model_path(entry, fname):
    return MODELS / entry["repo"].split("/")[-1] / fname


def installed_model(st, entry):
    rec = st["models"].get(entry["id"])
    if rec and Path(rec["path"]).exists():
        return rec
    return None


def engine_for(entry, build=False):
    """The engine a model runs on (installing the release engine if needed). Dory: built only if build=True."""
    if not usable(entry):
        return None
    return dory_engine(build) if entry["engine"] == "dory" else install_engine()


def model_status(entry, st=None):
    st = st or state()
    loc = installed_model(st, entry)
    rem = remote_file(entry)
    if rem and rem.get("error"):
        return loc, rem, "offline" if loc else "unreachable"
    if not rem:
        if loc:
            return loc, None, "installed"
        planned = entry.get("planned", "later")
        return None, None, "coming in a future release" if planned == "later" else f"coming soon in {planned}"
    if not loc:
        return None, rem, "available"
    if vtuple(rem["version"]) > vtuple(loc["version"]):
        return loc, rem, f"update: {loc['version']} -> {rem['version']}"
    if rem.get("sha256") and loc.get("sha256") and rem["sha256"] != loc["sha256"] and rem["file"] == loc["file"]:
        return loc, rem, "update: new build of " + loc["version"]
    return loc, rem, "installed"


def download_model(entry, rem):
    from huggingface_hub import hf_hub_download
    dest = model_path(entry, rem["file"])
    if dest.exists() and rem.get("sha256") and sha256_of(dest) == rem["sha256"] and \
            all(model_path(entry, n).exists() for n in rem.get("parts", [])):
        path = dest
    else:
        say(f"Downloading {entry['name']}: {rem['file']} ({human(rem['size'])})"
            + (f", in {len(rem['parts'])} parts" if rem.get("parts") else ""))
        for n in rem.get("parts", [])[1:]:  # part 1 last, so a finished part 1 means a complete set
            hf_hub_download(entry["repo"], n, local_dir=str(dest.parent))
        path = Path(hf_hub_download(entry["repo"], rem["file"], local_dir=str(dest.parent)))
    dr = entry.get("draft") or {}
    if dr.get("enabled"):
        from huggingface_hub import hf_hub_download as dl
        say(f"Downloading the draft model for faster answers: {dr['file']}")
        dl(entry["repo"], dr["file"], local_dir=str(dest.parent))
    st = state()
    for e in manifest()["models"]:  # models that share this file are installed too
        if e["repo"] == entry["repo"] and re.match(e["file_regex"], rem["file"]):
            st["models"][e["id"]] = {"path": str(path), "file": rem["file"], "version": rem["version"],
                                     "sha256": rem.get("sha256"), "repo": entry["repo"], "installed": time.time()}
    save_state(st)
    return path


_SHA = {}


def sha256_of(path):
    path = Path(path)
    k = (str(path), path.stat().st_size, path.stat().st_mtime)
    if k not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while b := f.read(1 << 22):
                h.update(b)
        _SHA[k] = h.hexdigest()
    return _SHA[k]


def model_table(st=None):
    st = st or state()
    ram = total_ram()
    rows = []
    for i, e in enumerate(manifest()["models"], 1):
        loc, rem, status = model_status(e, st)
        size = (rem or {}).get("size") or 0
        if not usable(e):
            status = DORY_NYI
        warn = ""
        # memory needed: file + context cache + runtime. Default margin for the small models; big models
        # with small caches (Ultra: mostly sliding-window layers) give their own overhead in the manifest.
        need = size + e["mem_overhead_gb"] * 1e9 if e.get("mem_overhead_gb") else size * 1.25 + 1.5e9
        if size and ram and need > ram:
            warn = "needs more memory than this computer has"
        rows.append((i, e, status, size, warn))
    return rows


def pickable(status):
    return status == "available" or status.startswith("update")


def print_models(rows):
    tier = None
    for i, e, status, size, warn in rows:
        if e["tier"] != tier:
            tier = e["tier"]
            say(f"\n  {tier}")
        sz = human(size) if size else ""
        base = e["base_model"].split("/")[-1]
        say(f"  {i:2d}. {e['name']:24s} {e['role']:10s} {base:26.26s} {sz:>9s}  {status}"
            + (f" ({warn})" if warn else ""))


def describe(e, status, size, warn):
    say(f"\n  {e['name']}  ({e['tier']}, {e['role']} model)")
    say(f"    {e['about']}")
    say(f"    Based on:  {e['base_model']}")
    say(f"    File:      {e['quant']} GGUF" + (f", {human(size)} download" if size else "")
        + (f", about {human(size * 1.2 + 1e9)} of memory while running" if size else ""))
    if e.get("note"):
        say(f"    Note:      {e['note']}")
    say(f"    License:   {e['license']}")
    say(f"    Details:   {e['model_page']}")
    say(f"    Status:    {status}" + (f"  (warning: {warn})" if warn else ""))


def parse_numbers(text):
    picked = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if re.fullmatch(r"\d+-\d+", part):
            lo, hi = map(int, part.split("-"))
            picked |= set(range(lo, hi + 1))
        elif part.isdigit():
            picked.add(int(part))
    return picked


def choose_models():
    """Show the models, let the user read about any of them, download only the ones they confirm."""
    rows = model_table()
    while True:
        say("\nModels (GGUF builds for computers; the Flipper One's NPU builds are not downloaded here):")
        print_models(rows)
        if any(pickable(r[2]) for r in rows):
            say("\nType model numbers (e.g. 2 or 1,5 or 1-3) to see what they are and choose them, or Enter to skip.")
        else:
            say("\nNothing to download right now (coming soon, or already installed).")
            say("Type model numbers to read about them, or Enter to continue.")
        a = ask("> ")
        if not a:
            return []
        nums = parse_numbers(a)
        chosen = [r for r in rows if r[0] in nums]
        if not chosen:
            say("No model with that number.")
            continue
        for r in chosen:
            describe(r[1], r[2], r[3], r[4])
        ok = [r for r in chosen if pickable(r[2])]
        for r in chosen:
            if not pickable(r[2]):
                say(f"\n  {r[1]['name']} can't be downloaded: {r[2]}.")
        if not ok:
            continue
        files = {}
        for r in ok:
            files.setdefault(remote_file(r[1])["file"], r[3])
        say(f"\nDownload {', '.join(r[1]['name'] for r in ok)} ({human(sum(files.values()))} in total)?")
        if yes("Download"):
            return [r[1] for r in ok]


def install_models(entries, replace_old=None):
    for e in entries:
        loc, rem, status = model_status(e)
        if not rem or rem.get("error"):
            say(f"{e['name']}: {status}")
            continue
        if not usable(e):
            say(f"{e['name']}: {DORY_NYI}")
            continue
        if e["engine"] == "dory" and not engine_for(e, build=True):
            say(f"{e['name']}: skipped (the Dory engine couldn't be built here)")
            continue
        old = loc["path"] if loc else None
        download_model(e, rem)
        if old and old != str(model_path(e, rem["file"])) and Path(old).exists():
            if replace_old if replace_old is not None else yes(f"Remove the old file {Path(old).name}?"):
                if not any(r["path"] == old for r in state()["models"].values()):
                    Path(old).unlink()


# ── knowledge base (RAG) ──────────────────────────────────────────────────────────────────────
# Same store and search as the knowledge tool the models were trained with (tools/knowledge.py).

SCHEMA = """CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
    source UNINDEXED, title, text, tags, tokenize = 'unicode61 tokenchars ''-_.:/''');"""
MAX_TEXT, CHUNK = 900, 1500
STOP = set("a an and are as at be by can do for from how i in is it me my of on or show "
           "the this to what when where which who why with you your".split())


def chunks(text, size=CHUNK):
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        while len(para) > size:
            out.append(para[:size])
            para = para[size:]
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def fts_query(q):
    terms = [t for t in re.findall(r"[\w][\w\-_.:/]*", q.lower()) if t not in STOP]
    if not terms:
        return None
    quoted = [f'"{t}"' for t in dict.fromkeys(terms)]
    phrase = f'"{" ".join(terms)}"' if len(terms) > 1 else None
    return " OR ".join(([phrase] if phrase else []) + quoted)


class Knowledge:
    def __init__(self):
        base = KB / "knowledge.db"
        self.base = (sqlite3.connect(f"file:{base}?mode=ro", uri=True, check_same_thread=False)
                     if base.exists() else None)
        KB.mkdir(parents=True, exist_ok=True)
        self.notes = sqlite3.connect(str(KB / "notes.db"), check_same_thread=False)
        self.notes.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _search(self, db, prefix, q, source, limit):
        sql = ("SELECT rowid, source, title, snippet(docs, 2, '', '', ' … ', 64), bm25(docs, 0, 4.0, 1.0, 2.0) "
               "FROM docs WHERE docs MATCH ?")
        args = [q]
        if source:
            sql += " AND source = ?"
            args.append(source)
        sql += " ORDER BY bm25(docs, 0, 4.0, 1.0, 2.0) LIMIT ?"
        args.append(limit)
        try:
            rows = db.execute(sql, args).fetchall()
        except sqlite3.OperationalError:
            return []
        return [{"id": f"{prefix}:{r[0]}", "source": r[1], "title": r[2], "text": r[3][:MAX_TEXT], "_score": r[4]}
                for r in rows]

    def search(self, query, source=None, limit=5):
        limit = max(1, min(int(limit or 5), 10))
        q = fts_query(query or "")
        if q is None:
            return {"error": "bad_query", "detail": "query has no searchable terms"}
        hits = []
        with self.lock:
            if self.base and source != "notes":
                hits += self._search(self.base, "doc", q, source, limit)
            if source in (None, "notes"):
                hits += self._search(self.notes, "note", q, None, limit)
        hits.sort(key=lambda h: h["_score"])
        for h in hits:
            h.pop("_score")
        return {"results": hits[:limit], "total": len(hits)}

    def add(self, title, text, tags=None):
        if not title or not text:
            return {"error": "bad_note", "detail": "title and text are required"}
        with self.lock:
            cur = self.notes.execute("INSERT INTO docs(source, title, text, tags) VALUES ('notes', ?, ?, ?)",
                                     (title[:200], text[:20000], " ".join(tags or [])))
            self.notes.commit()
        return {"ok": True, "id": f"note:{cur.lastrowid}"}

    def call(self, args):
        action = args.get("action")
        if action == "search":
            return self.search(args.get("query", ""), args.get("source"), args.get("limit", 5))
        if action == "add":
            return self.add(args.get("title", ""), args.get("text", ""), args.get("tags"))
        return {"error": "bad_action", "detail": "action must be search or add"}


def kb_datasets(update=False):
    """Download the knowledge datasets. Returns (ok repos, gated repos, failed repos)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    st = state()
    ok, gated, failed = [], [], []
    for d in manifest()["knowledge"]["datasets"]:
        rec = st["knowledge"].get(d["repo"])
        dest = KB / "datasets" / d["repo"].split("/")[-1]
        if rec and dest.exists() and not update:
            ok.append(d["repo"])
            continue
        say(f"Knowledge: downloading {d['repo']} ...")
        try:
            from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
            disable_progress_bars()
            try:
                snapshot_download(d["repo"], repo_type="dataset", local_dir=str(dest),
                                  allow_patterns=["*.jsonl.gz", "README.md"])
            finally:
                enable_progress_bars()
            sha = hf_api().dataset_info(d["repo"]).sha
            st["knowledge"][d["repo"]] = {"sha": sha, "source": d["source"], "time": time.time()}
            save_state(st)
            ok.append(d["repo"])
        except GatedRepoError:
            gated.append(d["repo"])
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
                gated.append(d["repo"])
            elif isinstance(e, RepositoryNotFoundError) or "404" in msg:
                failed.append((d["repo"], "not published yet"))
            else:
                failed.append((d["repo"], msg.splitlines()[0][:120]))
    return ok, gated, failed


def local_man_pages():
    """Man pages (sections 1 and 8) of what's installed on this computer, rendered as text."""
    if IS_WIN or not shutil.which("man"):
        return
    try:
        out = subprocess.run(["man", "-k", "."], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    pages = sorted({(m.group(1), m.group(2)) for m in re.finditer(r"^([^\s,(]+)[^(\n]*\(([18])[^)]*\)", out, re.M)})
    env = dict(os.environ, MANWIDTH="100", MANPAGER="cat", PAGER="cat", LC_ALL="C")
    say(f"  rendering {len(pages)} man pages from this computer...")
    for n, (name, sec) in enumerate(pages):
        try:
            r = subprocess.run(["man", sec, name], capture_output=True, text=True, timeout=20, env=env)
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = re.sub(r".\x08", "", r.stdout)
        if len(text) < 200:
            continue
        for part in re.split(r"\n(?=[A-Z][A-Z /-]{2,}\n)", text):
            head = part.strip().splitlines()[0].strip() if part.strip() else ""
            yield f"man {name}({sec}): {head.title()}", part, name
        if n and n % 500 == 0:
            say(f"    {n}/{len(pages)}")


def github_zip_docs(spec):
    url = f"https://github.com/{spec['repo']}/archive/{spec.get('branch', 'HEAD')}.zip"  # HEAD: default branch
    data = http_get(url, timeout=120)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/", 1)
            if len(parts) < 2 or not parts[1].startswith(spec["subdir"] + "/"):
                continue
            rel = parts[1][len(spec["subdir"]) + 1:]
            if not rel or not any(rel.endswith(x) for x in spec["exts"]):
                continue
            text = z.read(name).decode("utf-8", "replace")
            text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", html.unescape(text))
            if len(text) < 60:
                continue
            relp = Path(rel).with_suffix("")
            if spec["source"] == "flipper-one":
                yield f"{spec['title']}{' / '.join(relp.parts)}", text, " ".join(relp.parts)
            else:
                yield f"{spec['title']}{spec['repo'].split('/')[-1]}/{spec['subdir']}/{rel}", text, " ".join(relp.parts)


def build_index(force=False):
    """(Re)build knowledge.db from the downloaded datasets plus the sources built on this computer."""
    st = state()
    dsets = [(r, st["knowledge"][r]["sha"]) for r in sorted(st["knowledge"]) if "/" in r]
    fp = hashlib.sha1(json.dumps([dsets, manifest()["knowledge"]["local"]]).encode()).hexdigest()
    db_path = KB / "knowledge.db"
    if db_path.exists() and st["knowledge"].get("_index", {}).get("fingerprint") == fp and not force:
        return st["knowledge"]["_index"]
    say("Building the knowledge index (a few minutes the first time)...")
    tmp = KB / "knowledge.building.db"
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(str(tmp))
    db.executescript(SCHEMA)
    counts = {}
    for repo, _ in dsets:
        d = KB / "datasets" / repo.split("/")[-1]
        for f in sorted(d.rglob("*.jsonl.gz")):
            rows = []
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    rows.append((r["source"], r["title"], r["text"], r.get("tags", "")))
                    if len(rows) >= 5000:
                        db.executemany("INSERT INTO docs(source, title, text, tags) VALUES (?,?,?,?)", rows)
                        counts[r["source"]] = counts.get(r["source"], 0) + len(rows)
                        rows = []
            if rows:
                db.executemany("INSERT INTO docs(source, title, text, tags) VALUES (?,?,?,?)", rows)
                counts[rows[0][0]] = counts.get(rows[0][0], 0) + len(rows)
        say(f"  {repo}: indexed")
    for spec in manifest()["knowledge"]["local"]:
        try:
            gen = local_man_pages() if spec["kind"] == "man" else github_zip_docs(spec)
            n = 0
            for title, text, tags in gen:
                for i, part in enumerate(chunks(text)):
                    db.execute("INSERT INTO docs(source, title, text, tags) VALUES (?,?,?,?)",
                               (spec["source"], title if i == 0 else f"{title} (cont. {i + 1})", part, tags))
                    n += 1
            counts[spec["source"]] = counts.get(spec["source"], 0) + n
            say(f"  {spec['source']} ({spec['kind']}): {n} passages" + ("" if n else " (none on this computer)"))
        except Exception as e:  # noqa: BLE001
            say(f"  {spec['source']}: skipped ({str(e).splitlines()[0][:100]})")
    db.commit()
    db.execute("INSERT INTO docs(docs) VALUES ('optimize')")
    db.commit()
    db.close()
    tmp.replace(db_path)
    st = state()
    st["knowledge"]["_index"] = {"fingerprint": fp, "counts": counts, "built": time.time()}
    save_state(st)
    say(f"Knowledge index ready: {sum(counts.values()):,} passages.")
    return st["knowledge"]["_index"]


def ensure_knowledge(update=False):
    ok, gated, failed = kb_datasets(update=update)
    for repo, why in failed:
        say(f"  knowledge dataset {repo}: {why}")
    build_index()
    return gated


def gated_warning(gated):
    if gated:
        say("\n" + "!" * 78)
        say(f"WARNING: {WARN_GATED}:")
        for g in gated:
            say(f"  - https://huggingface.co/datasets/{g}")
        say("Then run:  delphyn login   and   delphyn start")
        say("!" * 78)


# ── tools offered to the model ────────────────────────────────────────────────────────────────

class Tools:
    def __init__(self, kb):
        self.kb = kb
        self.defs = manifest()["tools"]
        self.nyi = manifest()["not_implemented"]

    def call(self, name, args):
        if name == "knowledge":
            return self.kb.call(args)
        if name not in {t["function"]["name"] for t in self.defs}:
            return {"error": "unknown_tool", "detail": f"there is no tool named {name}"}
        return {"error": "not_implemented", "detail": self.nyi.format(tool=name)}


# ── the engine process ────────────────────────────────────────────────────────────────────────

def free_port(preferred=0):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
        except OSError:
            s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Engine:
    def __init__(self):
        self.proc, self.entry, self.port, self.lock = None, None, None, threading.Lock()
        self.status, self.loops = "idle", None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def load(self, entry, loops=None):
        with self.lock:
            loops = dory_loops(loops) if entry["engine"] == "dory" else None
            if self.entry and self.entry["id"] == entry["id"] and self.loops == loops \
                    and self.proc and self.proc.poll() is None:
                return
            self.stop()
            rec = installed_model(state(), entry)
            if not rec:
                raise RuntimeError(f"{entry['name']} is not installed")
            eng = engine_for(entry)
            if not eng:
                raise RuntimeError(f"{entry['name']} needs an engine that isn't available on this computer yet")
            for attempt in ("gpu", "cpu"):
                self.status = f"loading {entry['name']}"
                self.port = free_port()
                ctx = str(manifest().get("context", 8192))
                cmd = [eng["server"], "-m", rec["path"], "--jinja", "-c", ctx, "--port", str(self.port),
                       "--host", "127.0.0.1", "-np", "1", "--no-webui",
                       "-ngl", "99" if eng.get("gpu") and attempt == "gpu" else "0"]
                dr = entry.get("draft") or {}
                dfile = Path(rec["path"]).parent / dr.get("file", "") if dr.get("enabled") else None
                if dfile and dfile.is_file():  # speculative decoding: a small draft proposes, the model checks
                    cmd += ["-md", str(dfile), "--spec-type", dr["spec_type"],
                            "-ngld", "99" if eng.get("gpu") and attempt == "gpu" else "0"]
                if loops:  # Dory: loop count (1-4) and NVIDIA's settings for its llama.cpp support
                    cmd += ["--override-kv", f"dory.num_loops=int:{loops},dory.recurrent_kv_cache_mode=str:per_loop",
                            "--flash-attn", "off", "--no-context-shift"]
                LOGS.mkdir(parents=True, exist_ok=True)
                log = open(LOGS / "engine.log", "w")
                flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {"start_new_session": True}
                self.proc = subprocess.Popen(cmd, stdout=log, stderr=log, cwd=str(Path(eng["server"]).parent), **flags)
                deadline = time.time() + 900
                while time.time() < deadline and self.proc.poll() is None:
                    try:
                        if json.loads(http_get(f"http://127.0.0.1:{self.port}/health", 5)).get("status") == "ok":
                            self.entry, self.status, self.loops = entry, "ready", loops
                            if loops:
                                st = state()
                                st["dory_loops"] = loops
                                save_state(st)
                            return
                    except Exception:  # noqa: BLE001
                        time.sleep(1)
                self.stop()
                if attempt == "gpu" and eng.get("gpu"):
                    say("  the engine didn't start on the GPU; retrying on the CPU")
                    continue
                break
            self.status = "error"
            tail = (LOGS / "engine.log").read_text(errors="replace")[-1500:]
            raise RuntimeError(f"the engine failed to load {entry['name']}:\n{tail}")


# ── chat (tool loop) ──────────────────────────────────────────────────────────────────────────

def chat_stream(engine, tools, messages, settings, emit, cancel):
    """Run the model with tools until it answers. Emits events; returns the new messages."""
    entry = engine.entry
    sys_prompt = manifest()["system_prompt"]
    convo = [{"role": "system", "content": sys_prompt}] + messages
    new = []
    sampling = dict(entry.get("sampling", {}))
    sampling.update({k: v for k, v in (settings or {}).items() if k in ("temperature", "top_p", "top_k", "min_p")})
    for _round in range(8):
        body = {"messages": convo + new, "tools": tools.defs, "stream": True, "max_tokens": 2048, **sampling}
        if entry.get("template_kwargs"):
            body["chat_template_kwargs"] = entry["template_kwargs"]
        req = urllib.request.Request(f"http://127.0.0.1:{engine.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        content, calls, finish = "", {}, None
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                if cancel.is_set():
                    emit({"type": "stopped"})
                    if content:
                        new.append({"role": "assistant", "content": content})
                    return new
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ch = json.loads(data)["choices"][0]
                d = ch.get("delta", {})
                if d.get("content"):
                    content += d["content"]
                    emit({"type": "token", "text": d["content"]})
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["args"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
        if not calls:
            new.append({"role": "assistant", "content": content})
            emit({"type": "done", "finish": finish})
            return new
        tcs = [{"id": c["id"] or f"call_{secrets.token_hex(4)}", "type": "function",
                "function": {"name": c["name"], "arguments": c["args"] or "{}"}} for _, c in sorted(calls.items())]
        new.append({"role": "assistant", "content": content or "", "tool_calls": tcs})
        for tc in tcs:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None
            emit({"type": "tool_call", "name": tc["function"]["name"], "args": args if args is not None
                  else tc["function"]["arguments"]})
            result = (tools.call(tc["function"]["name"], args) if isinstance(args, dict)
                      else {"error": "bad_arguments", "detail": "arguments were not valid JSON"})
            emit({"type": "tool_result", "name": tc["function"]["name"], "result": result})
            new.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                        "content": json.dumps(result, ensure_ascii=False)})
    emit({"type": "done", "finish": "tool_limit"})
    return new


# ── web server + chat window ──────────────────────────────────────────────────────────────────

class App:
    def __init__(self):
        self.engine = Engine()
        self.kb = Knowledge()
        self.tools = Tools(self.kb)
        self.token = secrets.token_urlsafe(16)
        self.cancel = threading.Event()
        self.server = None
        self.warnings = []

    def models(self):
        st = state()
        out = []
        for e in manifest()["models"]:
            rec = installed_model(st, e)
            if rec:
                out.append({"id": e["id"], "name": e["name"], "tier": e["tier"], "role": e["role"], "base": e["base"],
                            "version": rec["version"], "engine": e["engine"],
                            "available": bool(engine_for(e)), "dory": e["engine"] == "dory"})
        return out

    def status(self):
        idx = state()["knowledge"].get("_index", {})
        return {"app": APP_VERSION, "release": manifest().get("release"), "models": self.models(),
                "loaded": self.engine.entry["id"] if self.engine.entry else None, "engine": self.engine.status,
                "knowledge": {"passages": sum(idx.get("counts", {}).values()), "sources": idx.get("counts", {})},
                "loops": self.engine.loops, "dory_loops": dory_loops(),
                "loop_range": manifest()["engine"].get("dory", {}).get("loops", {"min": 1, "max": 4}),
                "warnings": self.warnings}

    def shutdown(self):
        self.engine.stop()
        if self.server:
            threading.Thread(target=self.server.shutdown, daemon=True).start()


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            return self.headers.get("X-Delphyn-Token") == app.token

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, UI_HTML.replace("__TOKEN__", app.token).encode(), "text/html; charset=utf-8")
            if self.path == "/api/status":
                return self._send(200, app.status())
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authed():
                return self._send(403, {"error": "forbidden"})
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/load":
                entry = next((e for e in manifest()["models"] if e["id"] == req.get("model")), None)
                if not entry:
                    return self._send(400, {"error": "unknown model"})
                try:
                    app.engine.load(entry, req.get("loops"))
                    return self._send(200, {"ok": True})
                except Exception as e:  # noqa: BLE001
                    return self._send(500, {"error": str(e)})
            if self.path == "/api/stop":
                app.cancel.set()
                return self._send(200, {"ok": True})
            if self.path == "/api/quit":
                self._send(200, {"ok": True})
                return app.shutdown()
            if self.path == "/api/chat":
                if not app.engine.entry or app.engine.status != "ready":
                    return self._send(409, {"error": "no model loaded"})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                app.cancel.clear()

                def emit(ev):
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                try:
                    new = chat_stream(app.engine, app.tools, req.get("messages", []), req.get("settings"), emit, app.cancel)
                    emit({"type": "messages", "messages": new})
                except (BrokenPipeError, ConnectionResetError):
                    app.cancel.set()
                except Exception as e:  # noqa: BLE001
                    with contextlib.suppress(Exception):
                        emit({"type": "error", "error": str(e)[:400]})
                return
            self._send(404, {"error": "not found"})
    return H


def browser_window(url):
    """A chat window: a Chromium-family browser in app mode if there is one, else the default browser."""
    cands = []
    if IS_WIN:
        for base in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", ""),
                     os.environ.get("LOCALAPPDATA", "")):
            for rel in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe",
                        r"BraveSoftware\Brave-Browser\Application\brave.exe"):
                cands.append(str(Path(base) / rel))
    elif IS_MAC:
        for app_ in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            for root in ("/Applications", str(Path.home() / "Applications")):
                cands.append(f"{root}/{app_}.app/Contents/MacOS/{app_}")
    else:
        cands = [shutil.which(b) or "" for b in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                                                   "microsoft-edge", "brave-browser")]
    cmds = [[c] for c in cands if c and Path(c).exists()]
    if not IS_WIN and not IS_MAC and shutil.which("flatpak"):  # browsers installed as Flatpaks (SteamOS, Fedora...)
        apps = subprocess.run(["flatpak", "list", "--app", "--columns=application"], capture_output=True,
                              text=True).stdout.split()
        cmds += [["flatpak", "run", a] for a in ("com.google.Chrome", "org.chromium.Chromium",
                                                 "com.microsoft.Edge", "com.brave.Browser") if a in apps]
    for c in cmds:
        if c:
            # Own profile: a separate app window even when the browser is open. Flatpaks can't write there.
            prof = [] if c[0] == "flatpak" else [f"--user-data-dir={HOME / 'window-profile'}"]
            with contextlib.suppress(OSError):
                subprocess.Popen(c + [f"--app={url}", "--window-size=1100,860", "--no-first-run",
                                      "--no-default-browser-check"] + prof,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 **({"start_new_session": True} if not IS_WIN else {}))
                return
    webbrowser.open(url)


def running():
    run = load_json(RUN_FILE, None)
    if not run:
        return None
    try:
        http_get(f"http://127.0.0.1:{run['port']}/api/status", 3)
        return run
    except Exception:  # noqa: BLE001
        RUN_FILE.unlink(missing_ok=True)
        return None


def cmd_stop(_a=None):
    run = running()
    if not run:
        say("Delphyn isn't running.")
        return
    req = urllib.request.Request(f"http://127.0.0.1:{run['port']}/api/quit", data=b"{}",
                                 headers={"X-Delphyn-Token": run["token"], "Content-Type": "application/json"})
    with contextlib.suppress(Exception):
        urllib.request.urlopen(req, timeout=10).read()
    for _ in range(40):
        if not running():
            break
        time.sleep(0.5)
    say("Delphyn stopped.")


# ── commands ──────────────────────────────────────────────────────────────────────────────────

def banner():
    say(f"Delphyn {APP_VERSION}: Flipper One Assistant models on this computer ({platform.system()} {ARCH}, "
        f"{human(total_ram())} RAM)")
    say(f"Install folder: {HOME}")


def make_launchers():
    """`delphyn` command in the install folder and a 'Delphyn Chat' shortcut."""
    script = HOME / "delphyn.py"
    if Path(__file__).resolve() != script.resolve():
        shutil.copy2(__file__, script)
    uv = HOME / "bin" / ("uv.exe" if IS_WIN else "uv")
    env = f'UV_PYTHON_INSTALL_DIR="{HOME / "python"}" UV_CACHE_DIR="{HOME / "cache" / "uv"}"'
    if IS_WIN:
        (HOME / "delphyn.cmd").write_text(
            f'@echo off\r\nset "UV_PYTHON_INSTALL_DIR={HOME / "python"}"\r\nset "UV_CACHE_DIR={HOME / "cache" / "uv"}"\r\n'
            f'"{uv}" run --quiet --python 3.13 --script "{script}" %*\r\n')
        lnk = Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs\Delphyn Chat.lnk"
        ps = (f'$s=(New-Object -ComObject WScript.Shell).CreateShortcut("{lnk}");$s.TargetPath="{HOME / "delphyn.cmd"}";'
              f'$s.Arguments="start";$s.WorkingDirectory="{HOME}";$s.Save()')
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)
        return HOME / "delphyn.cmd"
    launcher = HOME / "delphyn"
    launcher.write_text(f'#!/bin/sh\nexport {env}\nexec "{uv}" run --quiet --python 3.13 --script "{script}" "$@"\n')
    launcher.chmod(0o755)
    bindir = Path.home() / ".local" / "bin"
    with contextlib.suppress(OSError):
        bindir.mkdir(parents=True, exist_ok=True)
        link = bindir / "delphyn"
        if not link.exists():
            link.symlink_to(launcher)
    if IS_MAC:
        appdir = Path.home() / "Applications"
        appdir.mkdir(exist_ok=True)
        cmdf = appdir / "Delphyn Chat.command"
        cmdf.write_text(f'#!/bin/sh\nexec "{launcher}" start\n')
        cmdf.chmod(0o755)
    else:
        desk = Path.home() / ".local/share/applications/delphyn-chat.desktop"
        with contextlib.suppress(OSError):
            desk.parent.mkdir(parents=True, exist_ok=True)
            desk.write_text("[Desktop Entry]\nType=Application\nName=Delphyn Chat\nComment=Flipper One Assistant "
                            f"models\nExec={launcher} start\nTerminal=true\nCategories=Development;\n")
    return launcher


def cmd_setup(a):
    banner()
    check_app_version()
    install_engine()
    entries = choose_models()
    install_models(entries)
    gated = ensure_knowledge()
    launcher = make_launchers()
    say("\nSetup finished.")
    say(f"Start chatting:  {launcher} start" + ("" if IS_WIN else "   (or `delphyn start` in a new terminal)"))
    gated_warning(gated)
    if not a.no_start and yes("Start Delphyn now?"):
        cmd_start(a)


def ensure_ready(interactive=True):
    """Everything `start` needs: engine, at least one model, the knowledge index."""
    install_engine()
    st = state()
    have = [e for e in manifest()["models"] if installed_model(st, e)]
    if not have:
        say("No models installed yet.")
        if not interactive:
            sys.exit("Run `delphyn setup` to choose models.")
        install_models(choose_models())
        have = [e for e in manifest()["models"] if installed_model(state(), e)]
        if not have:
            sys.exit("No model installed; nothing to start.")
    for e in have:
        if e["engine"] == "dory" and usable(e):
            engine_for(e, build=True)  # first start, or the pinned Dory engine changed
    for e in have:  # a draft model switched on after the model was installed
        dr, rec = e.get("draft") or {}, installed_model(state(), e)
        if dr.get("enabled") and rec and not (Path(rec["path"]).parent / dr["file"]).is_file():
            from huggingface_hub import hf_hub_download
            say(f"Downloading the draft model for {e['name']} (faster answers): {dr['file']}")
            with contextlib.suppress(Exception):
                hf_hub_download(e["repo"], dr["file"], local_dir=str(Path(rec["path"]).parent))
    for e in have:  # files deleted by hand get re-downloaded
        rec = installed_model(state(), e)
        if not rec:
            install_models([e], replace_old=False)
    return ensure_knowledge()


def quick_updates():
    """Report (never install) newer releases, on start."""
    notes = []
    for e in manifest()["models"]:
        loc, rem, status = model_status(e)
        if loc and status.startswith("update"):
            notes.append(f"{e['name']}: {status}")
    eng = state()["engine"].get("llama.cpp")
    if eng and eng["build"] != manifest()["engine"]["llama_cpp_build"]:
        notes.append(f"engine: llama.cpp {eng['build']} -> {manifest()['engine']['llama_cpp_build']}")
    if vtuple(manifest().get("app_version", APP_VERSION)) > vtuple(APP_VERSION):
        notes.append(f"app: {APP_VERSION} -> {manifest()['app_version']}")
    return notes


def cmd_start(a):
    if running():
        run = running()
        say(f"Delphyn is already running: http://127.0.0.1:{run['port']}/")
        if not a.no_window:
            browser_window(f"http://127.0.0.1:{run['port']}/")
        return
    banner()
    gated = ensure_ready()
    app = App()
    if gated:
        app.warnings.append(WARN_GATED + ": " + ", ".join(gated))
    notes = quick_updates()
    if notes:
        app.warnings.append("Updates available (run `delphyn update`): " + "; ".join(notes))
        say("Updates available (run `delphyn update` to install):\n  " + "\n  ".join(notes))
    port = free_port(a.port or 8765)
    app.server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    save_json(RUN_FILE, {"port": port, "token": app.token, "pid": os.getpid()})
    url = f"http://127.0.0.1:{port}/"
    pick = a.model or state().get("last_model")
    models = app.models()
    ok_ids = {m["id"] for m in models if m["available"]}
    entry = next((e for e in manifest()["models"] if e["id"] == pick and pick in ok_ids), None) \
        or next((e for e in manifest()["models"] if e["id"] in ok_ids), None)
    if entry is None:
        sys.exit("None of the installed models can run in this app yet. Run `delphyn models` to add another.")

    def loader():
        try:
            say(f"Loading {entry['name']}...")
            app.engine.load(entry, a.loops)
            st = state()
            st["last_model"] = entry["id"]
            save_state(st)
            say(f"{entry['name']} is ready.")
        except Exception as e:  # noqa: BLE001
            say(f"Couldn't load {entry['name']}: {e}")
    threading.Thread(target=loader, daemon=True).start()
    say(f"\nDelphyn is running at {url}  (Ctrl+C here, `delphyn stop`, or Quit in the window to stop)")
    gated_warning(gated)
    if not a.no_window:
        browser_window(url)

    def on_signal(*_):
        say("\nStopping...")
        app.shutdown()
    signal.signal(signal.SIGINT, on_signal)
    with contextlib.suppress(AttributeError, ValueError):
        signal.signal(signal.SIGTERM, on_signal)
    try:
        app.server.serve_forever(poll_interval=0.5)
    finally:
        app.engine.stop()
        RUN_FILE.unlink(missing_ok=True)
        say("Delphyn stopped.")


def cmd_check(_a):
    banner()
    manifest(refresh=True)
    say("\nModels:")
    print_models(model_table())
    eng = state()["engine"].get("llama.cpp")
    want = manifest()["engine"]["llama_cpp_build"]
    say(f"\nEngine: {eng['build'] + ' (' + eng['variant'] + ')' if eng else 'not installed'}"
        + (f"  -> update available: {want}" if eng and eng["build"] != want else ""))
    st = state()
    say("\nKnowledge datasets:")
    for d in manifest()["knowledge"]["datasets"]:
        rec = st["knowledge"].get(d["repo"])
        try:
            sha = hf_api().dataset_info(d["repo"]).sha
            s = "not downloaded" if not rec else ("up to date" if rec["sha"] == sha else "update available")
        except Exception as e:  # noqa: BLE001
            s = ("gated: accept its terms and log in" if "gated" in str(e).lower() or "401" in str(e) or "403" in str(e)
                 else "not published yet" if "404" in str(e) else "unreachable")
        say(f"  {d['repo']:42s} {s}")
    if vtuple(manifest().get("app_version", APP_VERSION)) > vtuple(APP_VERSION):
        say(f"\nApp: {APP_VERSION} -> {manifest()['app_version']} available (run `delphyn update`).")


def cmd_update(_a):
    banner()
    manifest(refresh=True)
    check_app_version()
    want = manifest()["engine"]["llama_cpp_build"]
    eng = state()["engine"].get("llama.cpp")
    if eng and eng["build"] != want and yes(f"Update the engine to llama.cpp {want}?"):
        install_engine(force=True)
    ups = [e for e in manifest()["models"] if model_status(e)[2].startswith("update")]
    seen = set()
    for e in ups:
        loc, rem, status = model_status(e)
        if rem["file"] in seen:
            continue
        if yes(f"{e['name']}: {status}. Download it?"):
            seen.add(rem["file"])
            install_models([e])
    if yes("Check the knowledge datasets for updates and rebuild the index if needed?"):
        gated_warning(ensure_knowledge(update=True))
    say("Done.")


def cmd_models(_a):
    banner()
    rows = model_table()
    print_models(rows)
    installed = [r for r in rows if installed_model(state(), r[1])]
    if installed and yes("\nRemove any installed models?", default=False):
        nums = parse_numbers(ask("Numbers to remove: "))
        st = state()
        for r in installed:
            if r[0] in nums:
                rec = st["models"].pop(r[1]["id"], None)
                if rec and not any(x["path"] == rec["path"] for x in st["models"].values()):
                    Path(rec["path"]).unlink(missing_ok=True)
                say(f"Removed {r[1]['name']}.")
        save_state(st)
    install_models(choose_models())


def cmd_login(_a):
    from huggingface_hub import login
    say("Log in with a Hugging Face access token (https://huggingface.co/settings/tokens, 'read' is enough).")
    login()
    say("Logged in. Run `delphyn start` to finish downloading the knowledge datasets.")


def cmd_status(_a):
    banner()
    st = state()
    eng = st["engine"]
    say(f"Engine: {', '.join(f'{k} {v['build']} ({v['variant']})' for k, v in eng.items()) or 'not installed'}")
    say("Models:")
    for e in manifest()["models"]:
        rec = installed_model(st, e)
        if rec:
            say(f"  {e['name']:24s} {rec['version']}  {rec['file']}")
    idx = st["knowledge"].get("_index")
    say(f"Knowledge: {sum(idx['counts'].values()):,} passages ({', '.join(f'{k} {v:,}' for k, v in sorted(idx['counts'].items()))})"
        if idx else "Knowledge: not built")
    run = running()
    say(f"Running: {'yes, http://127.0.0.1:' + str(run['port']) + '/' if run else 'no'}")


def main():
    ap = argparse.ArgumentParser(prog="delphyn", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("setup", help="choose models; install the engine, models and knowledge base")
    p.add_argument("--no-start", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--loops", type=int, default=None)
    p = sub.add_parser("start", help="make sure everything is installed, start, open the chat window")
    p.add_argument("--model", default=None, help="model id, e.g. nano-pacific")
    p.add_argument("--loops", type=int, default=None, help="Dory models: loops per token, 1-4 (default 2; "
                   "more loops = better answers, slower)")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-window", action="store_true", help="don't open a window (use the URL)")
    for name, h in (("stop", "stop a running Delphyn"), ("check", "look for updates (changes nothing)"),
                    ("update", "install updates (asks first)"), ("models", "add or remove models"),
                    ("login", "log in to Hugging Face"), ("status", "what is installed")):
        sub.add_parser(name, help=h)
    a = ap.parse_args()
    HOME.mkdir(parents=True, exist_ok=True)
    if a.cmd is None:  # no command: set up if needed, then start
        a = ap.parse_args(["start"] if state()["models"] else ["setup"])
    {"setup": cmd_setup, "start": cmd_start, "stop": cmd_stop, "check": cmd_check, "update": cmd_update,
     "models": cmd_models, "login": cmd_login, "status": cmd_status}[a.cmd](a)


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Delphyn Chat</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1d2129;--muted:#667085;--line:#e3e6eb;--accent:#e8750c;--accent-ink:#fff;
--user:#fff1e3;--tool:#f2f4f7;--warn:#fff4d6;--warn-line:#f0c44c;--err:#fde8e8;--code:#f2f4f7}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--panel:#1c1f24;--ink:#e6e8eb;--muted:#9aa3af;--line:#2d3138;
--accent:#ff9a3c;--accent-ink:#1b1206;--user:#33261a;--tool:#23272e;--warn:#3a3010;--warn-line:#8a6d12;--err:#3d1d1d;--code:#23272e}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink);display:flex}
aside{width:270px;flex:none;border-right:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;padding:14px;gap:12px;overflow-y:auto}
main{flex:1;display:flex;flex-direction:column;min-width:0}
h1{font-size:17px;margin:0;display:flex;align-items:center;gap:8px}h1 span{color:var(--accent)}
label{font-size:12px;color:var(--muted);display:block;margin-bottom:4px;text-transform:uppercase;letter-spacing:.04em}
select,input[type=number],textarea,button{font:inherit;color:inherit}
select,input[type=number]{width:100%;padding:7px 8px;border:1px solid var(--line);border-radius:8px;background:var(--bg)}
button{border:1px solid var(--line);background:var(--bg);border-radius:8px;padding:7px 12px;cursor:pointer}
button:hover{border-color:var(--accent)}button.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
button:disabled{opacity:.5;cursor:default}
.muted{color:var(--muted);font-size:13px}.grow{flex:1}
#chats{overflow:auto;display:flex;flex-direction:column;gap:2px;min-height:60px}
#chats div{padding:6px 8px;border-radius:6px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:14px}
#chats div.on{background:var(--user)}#chats div:hover{background:var(--tool)}
#banner{display:none;padding:10px 16px;background:var(--warn);border-bottom:1px solid var(--warn-line);font-size:14px}
#log{flex:1;overflow:auto;padding:24px 0}
.msg{max-width:820px;margin:0 auto 14px;padding:0 24px}
.bubble{padding:10px 14px;border-radius:12px;overflow-wrap:anywhere}
.user .bubble{background:var(--user);margin-left:80px}
.assistant .bubble{background:var(--panel);border:1px solid var(--line)}
.err .bubble{background:var(--err)}
.who{font-size:12px;color:var(--muted);margin:0 0 3px 4px}
details.tool{background:var(--tool);border-radius:8px;margin:6px 0;padding:6px 10px;font-size:13px}
details.tool summary{cursor:pointer;color:var(--muted)}details.tool pre{margin:6px 0 0;max-height:300px}
pre{background:var(--code);padding:10px;border-radius:8px;overflow:auto;font-size:13px;white-space:pre}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.92em}
p code,li code{background:var(--code);padding:1px 4px;border-radius:4px}
.bubble p{margin:.35em 0}.bubble ul,.bubble ol{margin:.35em 0;padding-left:1.4em}
.bubble h1,.bubble h2,.bubble h3{font-size:1.05em;margin:.6em 0 .3em}
form{border-top:1px solid var(--line);background:var(--panel);padding:12px 16px}
.row{max-width:820px;margin:0 auto;display:flex;gap:8px;align-items:flex-end}
textarea{flex:1;resize:none;min-height:44px;max-height:220px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--bg)}
#empty{max-width:640px;margin:12vh auto 0;text-align:center;color:var(--muted);padding:0 24px}
#empty b{color:var(--ink);font-size:19px;display:block;margin-bottom:6px}
.cursor::after{content:"▍";animation:b 1s steps(1) infinite;color:var(--accent)}@keyframes b{50%{opacity:0}}
.kb{font-size:13px;line-height:1.5}
@media (max-width:760px){aside{display:none}}
</style>
</head>
<body>
<aside>
  <h1><span>◆</span> Delphyn</h1>
  <div><label for="model">Model</label><select id="model"></select>
    <div id="mstate" class="muted" style="margin-top:4px"></div>
    <div id="loopbox" style="display:none;margin-top:8px"><label for="loops">Loops (Dory)</label>
      <select id="loops" title="How many times Dory runs its shared block per token: more loops give better answers but are slower. 2 is the default."></select>
      <div class="muted" style="margin-top:3px">1 fastest · 2 default · 4 most accurate</div></div></div>
  <button id="newchat">New chat</button>
  <div class="grow" style="display:flex;flex-direction:column;min-height:110px"><label>Chats</label><div id="chats" style="flex:1"></div></div>
  <details class="kb"><summary class="muted" id="kbsum">Knowledge base</summary><div id="kb" class="muted" style="margin-top:4px"></div></details>
  <details><summary class="muted">Settings</summary>
    <div style="margin-top:8px"><label for="temp">Temperature (blank: model default)</label>
    <input id="temp" type="number" min="0" max="2" step="0.1" placeholder="default"></div>
    <p class="muted">Only the <b>knowledge</b> tool works in this preview. Other tools reply "not implemented yet".</p>
  </details>
  <button id="quit" title="Stop Delphyn and the engine">Quit Delphyn</button>
  <div id="ver" class="muted"></div>
</aside>
<main>
  <div id="banner"></div>
  <div id="log"></div>
  <form id="f"><div class="row">
    <textarea id="q" rows="1" placeholder="Ask about the Flipper One, Linux, radio, security tools, code…"></textarea>
    <button id="send" class="primary" type="submit">Send</button>
    <button id="stop" type="button" style="display:none">Stop</button>
  </div></form>
</main>
<script>
const TOKEN = "__TOKEN__";
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let status = null, busy = false, chats = JSON.parse(localStorage.getItem("delphyn.chats") || "[]"), cur = null;

function save(){ localStorage.setItem("delphyn.chats", JSON.stringify(chats.slice(0, 100))); }
function api(path, body){ return fetch(path, {method:"POST", headers:{"Content-Type":"application/json","X-Delphyn-Token":TOKEN}, body:JSON.stringify(body||{})}); }

// Minimal, safe markdown: everything is escaped first; only code, emphasis, headings, lists, links (https) are formatted.
function md(src){
  const blocks = String(src).split(/```/);
  return blocks.map((b, i) => {
    if (i % 2) { const nl = b.indexOf("\n"); return "<pre><code>" + esc(nl >= 0 ? b.slice(nl + 1) : b) + "</code></pre>"; }
    let h = esc(b);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>")
         .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
         .replace(/\[([^\]\n]+)\]\((https:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    const out = []; let list = null;
    for (const line of h.split("\n")) {
      const m = line.match(/^\s*(?:([-*])|(\d+)\.)\s+(.*)$/), hd = line.match(/^(#{1,3})\s+(.*)$/);
      if (m) { const t = m[1] ? "ul" : "ol"; if (list !== t) { if (list) out.push(`</${list}>`); out.push(`<${t}>`); list = t; } out.push(`<li>${m[3]}</li>`); continue; }
      if (list) { out.push(`</${list}>`); list = null; }
      if (hd) out.push(`<h3>${hd[2]}</h3>`); else if (line.trim()) out.push(`<p>${line}</p>`);
    }
    if (list) out.push(`</${list}>`);
    return out.join("");
  }).join("");
}

function toolCard(name, args, result){
  const d = document.createElement("details"); d.className = "tool";
  const nyi = result && result.error === "not_implemented";
  const n = result && result.results ? ` (${result.results.length} results)` : "";
  d.innerHTML = `<summary>${nyi ? "⚠ " : "Tool: "}${esc(name)}${nyi ? ": not implemented yet" : n}</summary>`
    + `<pre>${esc(JSON.stringify(args, null, 1))}</pre>` + (result ? `<pre>${esc(JSON.stringify(result, null, 1))}</pre>` : "");
  return d;
}

function addMsg(role, text){
  const wrap = document.createElement("div"); wrap.className = "msg " + role;
  wrap.innerHTML = `<div class="who">${role === "user" ? "You" : role === "err" ? "Error" : esc(modelName())}</div><div class="bubble"></div>`;
  const b = wrap.querySelector(".bubble"); if (text != null) b.innerHTML = role === "user" ? esc(text).replace(/\n/g, "<br>") : md(text);
  $("empty")?.remove(); $("log").appendChild(wrap); scrollDown(); return b;
}
function scrollDown(){ const l = $("log"); if (l.scrollHeight - l.scrollTop - l.clientHeight < 200) l.scrollTop = l.scrollHeight; }
function modelName(){ const m = status && status.models.find(m => m.id === (cur && cur.model) ) || status && status.models.find(m => m.id === status.loaded); return m ? m.name : "Delphyn"; }

function render(){
  $("log").innerHTML = "";
  if (!cur || !cur.messages.length) {
    $("log").innerHTML = `<div id="empty"><b>Ask the Flipper One assistant anything</b>It searches its knowledge base (man pages, tldr, CVEs, Flipper docs and code, ham radio, ROS, Rust and Python docs) when it needs to.</div>`;
  }
  let pending = {};
  for (const m of (cur ? cur.messages : [])) {
    if (m.role === "user") addMsg("user", m.content);
    else if (m.role === "assistant") {
      if (m.tool_calls) { for (const tc of m.tool_calls) pending[tc.id] = tc; if (m.content) addMsg("assistant", m.content); }
      else addMsg("assistant", m.content || "");
    } else if (m.role === "tool") {
      const tc = pending[m.tool_call_id]; let args = {}; try { args = JSON.parse(tc.function.arguments); } catch (e) {}
      let res = null; try { res = JSON.parse(m.content); } catch (e) {}
      const w = document.createElement("div"); w.className = "msg"; w.appendChild(toolCard(m.name, args, res)); $("log").appendChild(w);
    }
  }
  $("log").scrollTop = $("log").scrollHeight; listChats();
}
function listChats(){
  $("chats").innerHTML = "";
  for (const c of chats) {
    const d = document.createElement("div"); d.textContent = c.title || "New chat"; if (c === cur) d.className = "on";
    d.onclick = () => { if (!busy) { cur = c; render(); } }; $("chats").appendChild(d);
  }
}
function newChat(){ cur = {id: Date.now(), title: "", model: $("model").value, messages: []}; chats.unshift(cur); save(); render(); $("q").focus(); }

async function refresh(){
  try { status = await (await fetch("/api/status")).json(); } catch (e) { $("mstate").textContent = "Delphyn isn't running."; return; }
  const sel = $("model"), keep = sel.value || status.loaded;
  if (sel.options.length !== status.models.length) {
    sel.innerHTML = "";
    for (const m of status.models) {
      const o = document.createElement("option"); o.value = m.id; o.disabled = !m.available;
      o.textContent = m.name + (m.available ? "" : " (unavailable for inference)"); o.title = `${m.base}, ${m.version}`; sel.appendChild(o);
    }
  }
  if (keep) sel.value = keep;
  const cur_m = status.models.find(m => m.id === sel.value), lb = $("loops");
  $("loopbox").style.display = cur_m && cur_m.dory ? "" : "none";
  if (!lb.options.length) for (let i = status.loop_range.min; i <= status.loop_range.max; i++) {
    const o = document.createElement("option"); o.value = i; o.textContent = i + (i === 2 ? " (default)" : ""); lb.appendChild(o); }
  if (document.activeElement !== lb) lb.value = status.loops || status.dory_loops;
  const sm = status.models.find(m => m.id === sel.value);
  $("mstate").textContent = (sm ? `${sm.base} · ${sm.version} · ` : "") + (status.engine === "ready" && status.loaded === sel.value ? "Ready" :
    status.engine.startsWith("loading") ? status.engine[0].toUpperCase() + status.engine.slice(1) + "…" :
    status.engine === "error" ? "Couldn't load this model (see the terminal)" : "Not loaded");
  const k = status.knowledge;
  $("kbsum").textContent = k.passages ? `Knowledge base: ${k.passages.toLocaleString()} passages` : "Knowledge base: not built";
  $("kb").innerHTML = Object.entries(k.sources).filter(([s, n]) => n > 0).map(([s, n]) => `${esc(s)}: ${n.toLocaleString()}`).join("<br>");
  $("ver").textContent = `App ${status.app} · models ${status.release}`;
  if (status.warnings.length) { $("banner").style.display = "block"; $("banner").innerHTML = status.warnings.map(esc).join("<br>"); }
  $("send").disabled = busy || status.engine !== "ready";
}

async function loadModel(){
  const id = $("model").value; $("mstate").textContent = "Loading…"; $("send").disabled = true;
  const r = await api("/api/load", {model: id, loops: parseInt($("loops").value) || null}); const j = await r.json();
  if (!r.ok) addMsg("err").textContent = j.error;
  if (cur && !cur.messages.length) cur.model = id;
  refresh();
}
$("model").onchange = loadModel;
$("loops").onchange = () => { if (!busy) loadModel(); };
$("newchat").onclick = () => !busy && newChat();
$("quit").onclick = async () => { if (confirm("Stop Delphyn and its engine?")) { await api("/api/quit"); document.body.innerHTML = '<p style="margin:20vh auto;text-align:center;color:gray">Delphyn stopped. You can close this window.</p>'; } };
$("stop").onclick = () => api("/api/stop");
$("q").addEventListener("input", e => { e.target.style.height = "auto"; e.target.style.height = e.target.scrollHeight + "px"; });
$("q").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("f").requestSubmit(); } });

$("f").onsubmit = async e => {
  e.preventDefault();
  const text = $("q").value.trim(); if (!text || busy || !status || status.engine !== "ready") return;
  if (!cur) newChat();
  cur.messages.push({role: "user", content: text}); if (!cur.title) cur.title = text.slice(0, 60); save();
  $("q").value = ""; $("q").style.height = "auto"; addMsg("user", text); listChats();
  busy = true; $("send").style.display = "none"; $("stop").style.display = "";
  const settings = {}; if ($("temp").value !== "") settings.temperature = parseFloat($("temp").value);
  let bubble = addMsg("assistant", ""), acc = ""; bubble.classList.add("cursor");
  try {
    const r = await api("/api/chat", {messages: cur.messages, settings});
    if (!r.ok) throw new Error((await r.json()).error);
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    while (true) {
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream: true}); let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2); if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "token") { acc += ev.text; bubble.innerHTML = md(acc); scrollDown(); }
        else if (ev.type === "tool_call") { if (!acc) bubble.parentElement.remove(); const w = document.createElement("div"); w.className = "msg"; w.appendChild(toolCard(ev.name, ev.args, null)); $("log").appendChild(w); bubble = null; }
        else if (ev.type === "tool_result") { const cards = $("log").querySelectorAll("details.tool"); const c = cards[cards.length - 1]; c.replaceWith(toolCard(ev.name, ev.args || JSON.parse(c.querySelector("pre").textContent), ev.result)); bubble = addMsg("assistant", ""); bubble.classList.add("cursor"); acc = ""; }
        else if (ev.type === "messages") { cur.messages.push(...ev.messages); save(); }
        else if (ev.type === "error") throw new Error(ev.error);
      }
    }
  } catch (err) { addMsg("err").textContent = String(err.message || err); }
  if (bubble) { bubble.classList.remove("cursor"); if (!acc) bubble.parentElement.remove(); }
  busy = false; $("send").style.display = ""; $("stop").style.display = "none"; refresh(); render();
};

cur = chats[0] || null; if (!cur) newChat(); else render();
refresh(); setInterval(refresh, 3000);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
