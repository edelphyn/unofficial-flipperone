#!/usr/bin/env python3
"""Saved prompt state on the test board (the v0.2 app change, PLAN.md "App changes from the benchmarks").

For each 4 GB model, under the Flipper One load (tshark + memory held to the 2.1 GB budget), as the app would do it:
  1. start llama-server with --slot-save-path, send the app's first request (system prompt + all tools + a
     question): the time to first token is today's first answer; then save the slot (the processed prompt) to disk;
  2. stop the server and start a fresh one (a new chat, or the next time the app opens), restore the saved slot, and
     send a different first question: the time to first token is the first answer with the saved state.
Writes results/<board>-slot.json. Prints "done bench".
"""
import json
import subprocess
import time
import urllib.request

import pi_bench as pb

PORT = 8182
SLOTS = pb.W / "slots"
NEW_Q = "How do I see which Wi-Fi networks are around me?"


def call(path, body=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body or {}).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    return r, round(time.time() - t0, 2)


def start(path, engine):
    cmd = pb.PIN + [str((pb.DORY if engine == "dory" else pb.MAIN) / "llama-server"), "-m", str(path), "--jinja",
                    "-c", "8192", "--port", str(PORT), "--host", "127.0.0.1", "-np", "1", "--no-webui", "-ngl", "0",
                    "-t", "4", "--slot-save-path", str(SLOTS)]
    p = subprocess.Popen(cmd, stdout=open(pb.OUT / "server-slot.log", "a"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"server exited ({p.returncode})")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                return p, round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001
            pass
        if time.time() - t0 > 900:
            raise RuntimeError("server not ready after 15 min")
        time.sleep(1)


def stop(p):
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def ask(manifest, sampling, q):
    body = {"messages": [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": q}],
            "tools": manifest["tools"], "max_tokens": 128, "stream": False, **sampling}
    r, wall = call("/v1/chat/completions", body)
    tm = r.get("timings", {})
    return {"prompt_tokens": tm.get("prompt_n"), "cached_tokens": tm.get("cache_n"),
            "ttft_s": round((tm.get("prompt_ms") or 0) / 1000, 1), "wall_s": wall}


MARK = "QQMARKQQ"
HEADERS = ("<|im_start|>user", "<start_of_turn>user", "<|start_of_role|>user", "<|user|>")


def fixed_prefix(manifest):
    """The app's fixed prompt as the model's template renders it, up to (not including) the user's turn: the part
    every chat shares. Cut at the user-turn header, a special-token boundary, so it tokenizes the same alone."""
    body = {"messages": [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": MARK}],
            "tools": manifest["tools"]}
    r, _ = call("/apply-template", body)
    text = r["prompt"]
    head = text[:text.index(MARK)]
    cut = max(head.rfind(h) for h in HEADERS)
    return head[:cut] if cut > 0 else head


def prefix_variant(mid, path, engine, manifest, sampling):
    """Save the state at exactly the end of the fixed prompt (no question in it), as the app would at install."""
    out = {}
    p, _ = start(path, engine)
    prefix = fixed_prefix(manifest)
    r, out["prime_s"] = call("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True})
    r, out["save_s"] = call("/slots/0?action=save", {"filename": f"{mid}-prefix.bin"})
    out["slot_mb"] = round((SLOTS / f"{mid}-prefix.bin").stat().st_size / 1e6, 1)
    stop(p)
    p, out["reload_s"] = start(path, engine)
    r, out["restore_s"] = call("/slots/0?action=restore", {"filename": f"{mid}-prefix.bin"})
    out["restored_tokens"] = r.get("n_restored")
    out["with_saved_prefix"] = ask(manifest, sampling, NEW_Q)
    stop(p)
    pb.log(f"{mid}: fixed prompt primed in {out['prime_s']} s; restored {out['restored_tokens']} tokens; new "
           f"question: {out['with_saved_prefix']}")
    return out


def main():
    import sys
    prefix_only = "--prefix-only" in sys.argv
    pb.OUT.mkdir(parents=True, exist_ok=True)
    SLOTS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pb.W / "manifest.json").read_text())
    samp = {m["id"]: m.get("sampling", {}) for m in manifest["models"]}
    rf = pb.OUT / f"{pb.BOARD}-slot.json"
    res = json.loads(rf.read_text()) if rf.exists() else {"runs": {}}
    load = pb.Load()
    try:
        for mid in ("nano-pacific", "nano-atlantic", "nano-arctic"):
            f, engine, label = pb.MODELS[mid]
            path = pb.H / "models" / "nano" / f
            if not path.exists():
                pb.log(f"{mid}: {path} missing, skipped")
                continue
            out = res["runs"].get(mid, {}) if prefix_only else {"label": label}
            load.start()
            pb.cool()
            try:
                if prefix_only:
                    out["prefix"] = prefix_variant(mid, path, engine, manifest, samp.get(mid, {}))
                    raise StopIteration
                p, out["load_s"] = start(path, engine)
                out["first"] = ask(manifest, samp.get(mid, {}), pb.QUESTIONS[0])
                pb.log(f"{mid}: first answer without saved state: {out['first']}")
                r, out["save_s"] = call("/slots/0?action=save", {"filename": f"{mid}.bin"})
                out["slot_mb"] = round((SLOTS / f"{mid}.bin").stat().st_size / 1e6, 1)
                pb.log(f"{mid}: slot saved in {out['save_s']} s ({out['slot_mb']} MB)")
                stop(p)
                p, out["reload_s"] = start(path, engine)
                r, out["restore_s"] = call("/slots/0?action=restore", {"filename": f"{mid}.bin"})
                out["restored_tokens"] = r.get("n_restored")
                out["with_saved_state"] = ask(manifest, samp.get(mid, {}), NEW_Q)
                pb.log(f"{mid}: restored {out['restored_tokens']} tokens in {out['restore_s']} s; new question: "
                       f"{out['with_saved_state']}")
                stop(p)
            except StopIteration:
                pass
            except Exception as ex:  # noqa: BLE001
                out["error"] = str(ex)[:300]
                pb.log(f"{mid}: FAILED: {out['error']}")
            finally:
                load.stop()
                subprocess.run(["pkill", "-f", f"[l]lama-server .*--port {PORT}"], capture_output=True)
            res["runs"][mid] = out
            res["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            rf.write_text(json.dumps(res, indent=1))
    finally:
        load.stop()
    pb.log(f"results in {rf}")
    print("done bench", flush=True)


if __name__ == "__main__":
    main()
