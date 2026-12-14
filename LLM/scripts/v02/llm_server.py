"""Delphyn v0.2: run a local llama.cpp server for one model and talk to it (OpenAI-compatible chat API).

Used by the teacher comparison (scripts/v02/bakeoff/) and the data generators. Models are named in MODELS with
their GGUF path per machine kind ("mac" = macOS / Metal, "spark" = CUDA); paths are relative to the home folder.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
# key: label, GGUF (first shard), extra request fields, slots, context per slot
MODELS = {
    "gpt-oss-120b": {"label": "gpt-oss-120b (OpenAI, Apache-2.0), MXFP4",
                     "gguf": {"mac": "flipper-one-llm/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf",
                              "spark": "flipper-one-llm/runs/ultra_pacific-sft/gguf/gptoss-MXFP4_MOE.gguf",
                              "laptop": "flipper-one-llm/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf"},
                     "extra": {"chat_template_kwargs": {"reasoning_effort": "low"}}, "slots": 8, "ctx": 16384},
    "gpt-oss-120b-medium": {"label": "gpt-oss-120b, reasoning effort medium",
                            "gguf": {"mac": "flipper-one-llm/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf",
                                     "spark": "flipper-one-llm/runs/ultra_pacific-sft/gguf/gptoss-MXFP4_MOE.gguf",
                              "laptop": "flipper-one-llm/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf"},
                            "extra": {"chat_template_kwargs": {"reasoning_effort": "medium"}}, "slots": 8, "ctx": 16384},
    # long documents (gen_longdoc_data.py --task summary): whole documents up to 120K tokens + the answer
    "gpt-oss-120b-medium-long": {"label": "gpt-oss-120b, reasoning effort medium, long context",
                                 "gguf": {"mac": "flipper-one-llm/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf",
                                          "spark": "flipper-one-llm/runs/ultra_pacific-sft/gguf/gptoss-MXFP4_MOE.gguf"},
                                 "extra": {"chat_template_kwargs": {"reasoning_effort": "medium"}}, "slots": 2, "ctx": 131072},
    "laguna-s-2.1": {"label": "Laguna S 2.1 118B (Poolside, OpenMDW), UD-IQ4_XS, thinking on (as v0.1 used it)",
                     "gguf": {"mac": "flipper-one-llm/models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf",
                              "z13": "flipper-one-llm/models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf",
                              "spark": "flipper-one-llm/models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf"},
                     "extra": {"chat_template_kwargs": {"enable_thinking": True}}, "slots": 8, "ctx": 16384},
    "laguna-s-2.1-long": {"label": "Laguna S 2.1 118B, long context (checks long-document data)",
                          "gguf": {k: "flipper-one-llm/models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf"
                                   for k in ("mac", "z13", "spark")},
                          "extra": {"chat_template_kwargs": {"enable_thinking": True}}, "slots": 2, "ctx": 131072},
    "inkling-2-mini": {"label": "Inkling 2 Mini 26B (Thinking Machines, Apache-2.0), UD-Q8_K_XL: v0.1's main teacher",
                       "gguf": {"mac": "flipper-one-llm/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf",
                                "z13": "flipper-one-llm/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf",
                                "laptop": "flipper-one-llm/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf"},
                       "extra": {}, "slots": 8, "ctx": 16384},
    # test only (user, 2026-12-11): Black Forest Labs' block-diffusion LM, run with the community Flung patch's
    # llama-flung-server (one request at a time, its own sampler; context at most 16K)
    "flung-8b": {"label": "Flung 8B (Black Forest Labs, CC BY-NC 4.0), Q8_0: block diffusion, test only",
                 "gguf": {"laptop": "flipper-one-llm/models/flung-8b-gguf/flung-8b-Q8_0.gguf"},
                 "extra": {}, "slots": 1, "ctx": 16384, "runtime": "flung"},
    # 16 GB tier student candidates at the size they would ship (user, 2026-12-10: test gpt-oss-20b vs Inkling 2 Mini)
    "gpt-oss-20b": {"label": "gpt-oss-20b (OpenAI, Apache-2.0), MXFP4 (as released), reasoning effort low",
                    "gguf": {"laptop": "flipper-one-llm/models/gpt-oss-20b-gguf/gpt-oss-20b-MXFP4.gguf",
                             "z13": "flipper-one-llm/models/gpt-oss-20b-gguf/gpt-oss-20b-MXFP4.gguf"},
                    "extra": {"chat_template_kwargs": {"reasoning_effort": "low"}}, "slots": 8, "ctx": 16384},
    "inkling-2-mini-iq3": {"label": "Inkling 2 Mini 26B (Thinking Machines, Apache-2.0), UD-IQ3_XXS (the 16 GB tier size)",
                           "gguf": {"laptop": "flipper-one-llm/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf",
                                    "z13": "flipper-one-llm/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf"},
                           "extra": {}, "slots": 8, "ctx": 16384},
    "inkling-2-small": {"label": "Inkling 2 Small 594B (Thinking Machines, Apache-2.0), UD-Q4_K_XL",
                        "gguf": {"mac": "flipper-one-llm/models/inkling-2-small-gguf/UD-Q4_K_XL/"
                                        "Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf"},
                        "extra": {}, "slots": 8, "ctx": 16384},
    "gemma-4-31b": {"label": "Gemma 4 31B (Google, Apache-2.0), Q8_0",
                    "gguf": {"mac": "flipper-one-llm/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf",
                             "spark": "flipper-one-llm/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf"},
                    "extra": {}, "slots": 8, "ctx": 16384},
    "mistral-small-4": {"label": "Mistral Small 4 119B (Mistral AI, Apache-2.0), Q8_0",
                        "gguf": {"mac": "flipper-one-llm/models/mistral-small-4-gguf/Q8_0/"
                                        "Mistral-Small-4-119B-2603-Q8_0-00001-of-00004.gguf"},
                        "extra": {}, "slots": 8, "ctx": 16384},
    "mistral-large-4": {"label": "Mistral Large 4 1T (Mistral AI, Mistral Ecosystem open-weight license), UD-Q2_K_XL",
                        "gguf": {"mac": "flipper-one-llm/models/mistral-large-4-gguf/UD-Q2_K_XL/"
                                        "Mistral-Large-4-1T-A52B-UD-Q2_K_XL-00001-of-00009.gguf"},
                        "extra": {}, "slots": 8, "ctx": 16384},
    "mistral-large-3": {"label": "Mistral Large 3 675B (Mistral AI, Apache-2.0), UD-Q4_K_XL",
                        "gguf": {"mac": "flipper-one-llm/models/mistral-large-3-gguf/UD-Q4_K_XL/"
                                        "Mistral-Large-3-675B-Instruct-2512-UD-Q4_K_XL-00001-of-00008.gguf"},
                        "extra": {}, "slots": 8, "ctx": 16384},
    "ergo": {"label": "Amazon Ergo 1.1T (Amazon, Ergo open-weight license), IQ2_S",
             "gguf": {"mac": "flipper-one-llm/models/ergo-gguf/Ergo-IQ2_S-00001-of-00009.gguf"},
             "extra": {}, "slots": 8, "ctx": 16384},
}
# untouched base models for eval_v02.py (the per-skill comparison: base vs LoRA vs full fine-tune), 4-bit like the
# shipped models; GGUFs made by scripts/v02/base_gguf.sh into data/v02/base-gguf/ (same path on every machine)
def _base(label, f, extra=None, slots=4, ctx=16384, runtime=None):
    d = {"label": label + " (untouched base)", "gguf": {k: "flipper-one-v02/data/v02/base-gguf/" + f for k in ("laptop", "mac", "z13", "spark")},
         "extra": extra or {}, "slots": slots, "ctx": ctx}
    if runtime:
        d["runtime"] = runtime
    return d


MODELS.update({
    "base-lfm25": _base("LFM2.5 1.2B, Q4_K_M", "lfm25-Q4_K_M.gguf"),
    "base-lfm3": _base("LFM3 1.7B, Q4_K_M", "lfm3-Q4_K_M.gguf", {"chat_template_kwargs": {"enable_thinking": False}}),
    "base-gemma-e2b": _base("Gemma 4 E2B, Q4_K_M", "gemma-e2b-Q4_K_M.gguf"),
    "base-gemma-e4b": _base("Gemma 4 E4B, Q4_K_M", "gemma-e4b-Q4_K_M.gguf"),
    "base-granite": _base("Granite 4.2 8B, Q4_K_M", "granite-Q4_K_M.gguf", {"chat_template_kwargs": {"enable_thinking": False}}),
    "base-dory": _base("Dory 1.0 4B, Q4_K_M", "dory-Q4_K_M.gguf", {"chat_template_kwargs": {"enable_thinking": False}},
                       runtime="dory"),
    "base-gpt-oss-20b": _base("gpt-oss-20b, MXFP4", "gpt-oss-20b-MXFP4.gguf", {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    "base-inkling-2-mini": _base("Inkling 2 Mini 26B, UD-IQ3_XXS (the 16 GB size)", "Inkling-2-Mini-UD-IQ3_XXS.gguf",
                                 {"chat_template_kwargs": {"reasoning_effort": "none"}}),
    "base-gemma26": _base("Gemma 4 26B A4B, UD-IQ3_XXS (the 16 GB size)", "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf"),
})
DORY_SERVER = {"laptop": "flipper-one-llm/tools/llama.cpp-dory/build-cuda/bin/llama-server",
               "z13": "flipper-one-llm/tools/llama.cpp-dory/build-vulkan/bin/llama-server"}
SERVER = {"mac": "flipper-one-v02/tools/llama.cpp/build-metal/bin/llama-server",
          "spark": "flipper-one-llm/tools/llama.cpp/build-cuda/bin/llama-server",
          "z13": "flipper-one-llm/tools/llama.cpp/build-vulkan/bin/llama-server",
          "laptop": "flipper-one-llm/tools/llama.cpp/build-cuda/bin/llama-server"}
FLUNG_SERVER = {"laptop": "flipper-one-llm/tools/llama.cpp-flung/build-cuda/bin/llama-flung-server"}
SLOTS = {"z13": 4, "laptop": 2}  # shared-memory / 8 GB GPU machines: fewer parallel requests, smaller KV cache
# the laptop's CUDA build runs inside its llmcuda container (CUDA 12.9 runtime)
PREFIX = {"laptop": ["distrobox", "enter", "llmcuda", "--"]}
EXTRA_ARGS = {"laptop": ["-ub", "128", "-b", "512"]}  # small prompt batches: the scratch buffer fits 8 GB
AUTO_FIT = {"laptop"}  # no -ngl: llama.cpp splits GPU/RAM itself to fit the free GPU memory (8 GB card)


def kind():
    """mac (Metal), z13 (Vulkan, Radeon 8060S), spark (CUDA, arm64) or laptop (CUDA in the llmcuda container)."""
    import platform
    if sys.platform == "darwin":
        return "mac"
    if (HOME / SERVER["z13"]).exists():
        return "z13"
    return "spark" if platform.machine() == "aarch64" else "laptop"


class Server:
    def __init__(self, key, port=8191, log=None):
        self.key, self.cfg, self.port = key, dict(MODELS[key]), port
        self.cfg["slots"] = min(self.cfg["slots"], SLOTS.get(kind(), 99))
        self.url = f"http://127.0.0.1:{port}"
        self.log = Path(log) if log else Path(f"/tmp/llm-{key}.log")
        self.proc = None

    def __enter__(self):
        c, k = self.cfg, kind()
        if k == "mac":
            gguf = HOME / c["gguf"][k]
            size = sum(f.stat().st_size for f in gguf.parent.glob(re.sub(r"0+1-of-", "*-of-", gguf.name)))
            limit = int(subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout or 0)
            limit = limit * 2**20 if limit else 0.75 * int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                                                           text=True).stdout)
            if size + 30e9 > limit:
                raise RuntimeError(f"{self.key}: {size / 1e9:.0f} GB of weights won't fit the GPU limit ({limit / 1e9:.0f} GB); "
                                   "run `sudo sysctl iogpu.wired_limit_mb=480000` on the Mac (it resets at reboot)")
        cmd = [str(HOME / SERVER[k]), "-m", str(HOME / c["gguf"][k]), "--host", "127.0.0.1", "--port", str(self.port),
               "-np", str(c["slots"]), "-c", str(c["ctx"] * c["slots"]), "-ngl", "999", "--jinja", "-fa", "on",
               "--no-webui", "--metrics", *EXTRA_ARGS.get(k, [])]
        if k in AUTO_FIT:
            i = cmd.index("-ngl")
            del cmd[i:i + 2]
        if c.get("runtime") == "dory":  # Dory's looped layers need their own llama.cpp build
            cmd[0] = str(HOME / DORY_SERVER[k])
        if c.get("runtime") == "flung":  # no slots or llama-server flags; -ngl defaults to "as many layers as fit"
            cmd = [str(HOME / FLUNG_SERVER[k]), "-m", str(HOME / c["gguf"][k]), "--host", "127.0.0.1",
                   "--port", str(self.port), "-c", str(c["ctx"])]
        cmd = PREFIX.get(k, []) + cmd
        print(f"[server] {self.key}: {' '.join(cmd)}", flush=True)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 3600:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.key}: server exited ({self.proc.returncode}); see {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if json.load(r).get("status") == "ok":
                        print(f"[server] {self.key} ready in {time.time() - t0:.0f}s", flush=True)
                        return self
            except Exception:  # noqa: BLE001 (still loading)
                pass
            time.sleep(3)
        raise RuntimeError(f"{self.key}: server not ready after 1 h")

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if kind() in PREFIX:  # stopping the container client doesn't always stop the server inside it
            subprocess.run(PREFIX[kind()] + ["pkill", "-f", f"[l]lama-(flung-)?server .*--port {self.port}"], capture_output=True)

    def chat(self, messages, max_tokens=2048, temperature=0.3, timeout=1800):
        """(reply text, {"prompt_tokens", "completion_tokens", "seconds"})"""
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, **self.cfg["extra"]}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
        u = j.get("usage", {})
        return (j["choices"][0]["message"].get("content") or "",
                {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                 "seconds": round(time.time() - t0, 2)})


def first_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None
