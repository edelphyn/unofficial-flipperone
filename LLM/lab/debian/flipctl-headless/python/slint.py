"""Headless stand-in for the `slint` Python package, for running FlipCTL script apps in the lab.

Only what Flipper's `flipctl` module uses. Keys come from FLIPCTL_KEYS; each change on screen is
printed as text (see ../README.md)."""
import asyncio
import datetime
import enum
import os
import sys

_SPECIAL = {"up": "", "down": "", "left": "", "right": "", "ok": "\n",
            "back": "\b", "escape": "z", "close": "z", "view": "x", "power": "c", "edit": "v",
            "run": "b", "ptt": "a"}
_state = {"quit": False, "pages": [], "frame": 0, "last": None}
VISIBLE = {"visible_rows": 8}


class Image:
    pass


class ListModel(list):
    def row_count(self):
        return len(self)

    def row_data(self, i):
        return self[i]

    def set_row_data(self, i, v):
        self[i] = v


class TimerMode(enum.Enum):
    SingleShot = 0
    Repeated = 1


def _secs(d):
    return d.total_seconds() if isinstance(d, datetime.timedelta) else float(d) / 1000


class Timer:
    def __init__(self):
        self._h = None

    def start(self, mode, interval, cb):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # before run_event_loop: start once the loop is up
            _state.setdefault("pending", []).append(lambda: self.start(mode, interval, cb))
            return
        every = max(_secs(interval), 0.01)

        def fire():
            if _state["quit"]:
                return
            cb()
            _dump()
            if mode is TimerMode.Repeated:
                self._h = loop.call_later(every, fire)
        self._h = loop.call_later(every, fire)

    def stop(self):
        if self._h:
            self._h.cancel()

    @staticmethod
    def single_shot(interval, cb):
        try:
            asyncio.get_running_loop().call_later(_secs(interval), lambda: (cb(), _dump()))
        except RuntimeError:  # no loop yet: run now
            cb()


class _Page:
    def __init__(self):
        self.props, self.globals, self.callbacks = dict(VISIBLE), {}, {}
        _state["pages"].append(self)

    def set_property(self, k, v):
        self.props[k] = v

    def get_property(self, k):
        return self.props.get(k, 0)

    def set_global_property(self, g, k, v):
        self.globals[(g, k)] = v

    def get_global_property(self, g, k):
        return self.globals.get((g, k), 0)

    def set_global_callback(self, g, k, cb):
        self.callbacks[(g, k)] = cb

    def show(self):
        _dump()

    def hide(self):
        pass

    def run(self):
        self.show()
        run_event_loop()


class _Built:
    diagnostics = []

    def component(self, name):
        return type("Component", (), {"create": staticmethod(_Page)})


class native:  # noqa: N801  (mirrors slint.native)
    class Compiler:
        library_paths = {}

        def build_from_path(self, path):
            return _Built()


def quit_event_loop():
    _state["quit"] = True


def _text(p):
    """The page as text, by the mode flipctl's pages.slint shows."""
    out, mode = [], p.get("mode", 0)
    btns = p.get("buttons") or []
    if mode == 0:
        out.append("=== frame {n} [rows] ===")
        rows = list(p.get("rows") or [])
        off = int(p.get("offset", 0))
        for r in rows[off:off + 8]:
            k, label, value, pct = r.get("kind"), r.get("label", ""), r.get("value", ""), r.get("percent", 0)
            dim = " (dim)" if r.get("dim") else ""
            if k == 1:
                out.append("-" * 16)
            elif k == 2:
                out.append(f"{label} [{'#' * (int(pct) // 10):<10}] {value or str(pct) + '%'}{dim}")
            elif k == 3:
                out.append(f"{label}{dim}")
            elif k == 4:
                out.append(f"{label}  < {value} >")
            elif k == 5:
                out.append(f"## {label}  {value}")
            else:
                out.append(f"{label} ......... {value}{dim}")
        if len(rows) > off + 8:
            out.append(f"(more below: {len(rows) - off - 8} rows)")
    elif mode == 1:
        out.append(f"=== frame {{n}} [log: {p.get('log_title', '')}] ===")
        out += [str(x) for x in p.get("lines") or []]
        out.append(f"({p.get('total', 0)} lines, from {p.get('log_offset', 0)})")
    else:
        out.append("=== frame {n} [menu] ===")
        items, sel, top = list(p.get("items") or []), int(p.get("selected", 0)), int(p.get("scroll", 0))
        for i, it in enumerate(items[top:top + 5], top):
            right = (f"< {it.get('value', '')} >" if it.get("chevrons") else it.get("status", ""))
            tag = f" [{it['tag']}]" if it.get("tag") else ""
            out.append(f"{'>' if i == sel else ' '} {it.get('label', '')}{tag}  {right}".rstrip())
    out.append(" ".join(f"[{b}]" for b in btns))
    return "\n".join(out)


def _dump():
    for page in _state["pages"]:
        t = _text(page.props)
        if t != _state["last"]:
            _state["last"] = t
            _state["frame"] += 1
            print(t.replace("{n}", str(_state["frame"])), flush=True)


def _press(name):
    for page in _state["pages"]:
        cb = page.callbacks.get(("AppKeys", "key"))
        if cb:
            text = _SPECIAL.get(name, name)
            print(f">>> key {name}", flush=True)
            cb(text, True)
            cb(text, False)
            _dump()


async def _driver():
    keys = [k.strip().lower() for k in os.environ.get("FLIPCTL_KEYS", "").split(",") if k.strip()]
    await asyncio.sleep(0.05)
    for k in keys:
        if _state["quit"]:
            return
        if k.startswith("wait:"):
            await asyncio.sleep(float(k[5:]))
            continue
        _press(k)
        await asyncio.sleep(0.1)  # longer than the press flash, so the key lands before the next
    end = asyncio.get_running_loop().time() + float(os.environ.get("FLIPCTL_RUN_S", "2"))
    while not _state["quit"] and asyncio.get_running_loop().time() < end:
        await asyncio.sleep(0.02)
    if not _state["quit"]:
        print("--- (still running after the last key; stopped by the lab)", flush=True)
    _state["quit"] = True


def run_event_loop(task=None):
    async def main():
        for start in _state.pop("pending", []):
            start()
        jobs = [asyncio.ensure_future(_driver())]
        if task is not None:
            jobs.append(asyncio.ensure_future(task))
        while not _state["quit"]:
            for j in jobs[1:]:
                if j.done() and j.exception():
                    raise j.exception()
            await asyncio.sleep(0.02)
        for j in jobs:
            j.cancel()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(main())
        print("--- app closed" if _state["frame"] else "--- no frames drawn", flush=True)
        return
    raise RuntimeError("headless slint: run_event_loop called inside a running loop")


sys.modules.setdefault("slint.native", native)
