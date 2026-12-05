#!/usr/bin/env python3
"""Coding and ROS 2 training conversations, executed for real (teacher: Laguna S 2.1).

Built on gen_tool_data.py (same rollout, dedup index, tool contract, output format); this adds
coding categories, a language registry, the coding/ROS lab containers and code-specific checks.

Languages (LANGS): Python, C, C++, Rust, JavaScript (Node.js), Go, Bash. Adding one = an entry with its toolchain notes (and a
LANGS entry in eval_code.py for the public benchmark).

Categories
  code_write    write a program, script, library or tool; build, test and run it
  code_fix      the user's code has a bug or doesn't build: reproduce, fix, verify
  code_explain  explain or review code the user pastes (no tools needed)
  ros           ROS 2 Lyrical work in Python (rclpy), C++ (rclcpp) or Rust (rclrs): packages,
                nodes, topics, services, actions, parameters, launch files, custom interfaces,
                tf2, bags; built with colcon and checked with the ros2 CLI
  ros_question  ROS 2 concepts / migration / setup questions (no tools or a knowledge lookup)
  web           HTML/CSS/JS/TypeScript pages and Node.js servers, checked with headless Chromium,
                jsdom, node --test and curl on localhost
  flipctl_app   FlipCTL apps for the 256x144 panel: .fap.py / .fap.js scripts (run with scripted keys
                by flipctl-run on Flipper's real flipctl module, frames printed as text) and Rust
                apps on flipctl-app (cargo build/test offline in /opt/flipctl-slint/apps)
  flipctl_system  the code FlipCTL and its plugins are made of: D-Bus (NetworkManager, ModemManager,
                systemd, mocked by flipper-dbus), sysfs (battery gauge, charger, thermal zones, LEDs,
                from the fake RK3576 tree), GPIO chardev v2 (mocked), MCU protobuf, .deb packaging,
                plugin scripts (Python, Rust, C, Bash, Go)
  flipctl_question  FlipCTL concepts, answered from its docs

Acceptance (on top of gen_tool_data's checks): for code_write, code_fix and ros, the code must
have been compiled/run/tested in the lab AFTER the last file change, with exit code 0, and the
final answer must not be empty. Real execution: flab-code (Debian 13 + gcc/clang/rustc/cargo/
python3) for coding, flab-ros (Debian 13 + ROS 2 Lyrical from RoboStack + colcon + rclrs) for
ROS; both without network (lab/debian/Containerfile, targets code and ros). Both look like a Flipper
One, not the training machine: fake RK3576 /proc + /sys (lab/debian/fakehw.py, 8 CPUs, 8 GB, the
device's thermal zones, battery gauge, charger and LEDs) and commands pinned to 8 CPUs; containers
are created by lab/debian/code-lab.sh.

  envs/train/bin/python scripts/gen_code_data.py --url http://127.0.0.1:8092 --n 1500 --workers 3 \\
      --seed 300 --out data/gen/code-r1.jsonl
"""
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv
import shell_tools  # noqa: E402

LANGS = {
    "python": {"w": 30, "name": "Python", "notes": "python3 3.13 with pytest, numpy, pyserial, smbus2, requests "
               "(no pip downloads: no internet). Run with python3; test with pytest."},
    "c": {"w": 20, "name": "C", "notes": "gcc 14 / clang 19 (C17/C23), make, cmake, valgrind, gdb, "
          "libgpiod/libi2c headers. Build with -Wall -Wextra; check memory with valgrind when relevant."},
    "cpp": {"w": 25, "name": "C++", "notes": "g++ 14 / clang++ 19 (C++17/20/23), cmake + ninja, gdb, "
            "valgrind. Prefer modern C++ (RAII, std::span/optional/string_view)."},
    "rust": {"w": 25, "name": "Rust", "notes": "rustc/cargo 1.98 from trixie-backports (edition 2024), rustfmt, clippy; no crates.io "
             "access (no internet): standard library, plus crates already in the offline cache (zbus, tokio, serde, "
             "serde_json, toml, anyhow, thiserror, clap, prost, prost-build, gpiocdev, nix, log, env_logger). "
             "cargo build --offline / cargo test --offline / cargo run --offline."},
    "javascript": {"w": 15, "name": "JavaScript (Node.js)", "notes": "Node.js 20 with npm; global packages (NODE_PATH, no "
                   "downloads): express, ws, jsdom, typescript, esbuild, eslint, prettier. Test with node --test."},
    "go": {"w": 6, "name": "Go", "notes": "Go 1.24, standard library only (no module downloads). go run / go build / go test."},
    "bash": {"w": 8, "name": "Bash", "notes": "bash 5 with coreutils, jq, shellcheck. Check scripts with shellcheck and run them."},
}
ROS_LANGS = {"rclpy": ("Python", 40), "rclcpp": ("C++", 35), "rclrs": ("Rust", 25)}
TOPICS = ["a command-line tool", "a log or capture parser", "a serial/UART protocol decoder",
          "an I2C or SPI sensor driver (testable without the hardware via a mock)", "a GPIO controller",
          "a network utility (sockets, scanning the local lab, a small server/client)", "a CAN frame decoder",
          "file and binary format parsing (firmware headers, pcap, ELF, hex dumps)", "data processing and statistics",
          "a CLI for the Flipper Zero's serial interface", "an algorithm or data-structure task",
          "concurrency (threads, async, channels)", "a small embedded-style state machine", "unit tests for existing code",
          "a Makefile/CMake/Cargo build setup", "string/text processing", "a configuration file reader/writer",
          "a checksum, CRC or encoding routine", "error handling and robustness", "performance optimization"]
ROS_TOPICS = ["publisher and subscriber nodes", "a service server and client", "an action server and client",
              "parameters and dynamic reconfiguration", "a launch file (Python, XML or YAML)",
              "a custom message/service/action package", "QoS settings and why messages don't arrive",
              "tf2 transforms and frames", "recording and playing back a bag", "a node bridging a serial/UART "
              "device to ROS topics", "a sensor driver node publishing sensor_msgs", "timers and executors",
              "debugging with the ros2 CLI (node/topic/service/param/doctor)", "composition / components",
              "lifecycle nodes", "unit/launch tests for a package", "porting a ROS 1 node to ROS 2",
              "micro-ROS concepts for a microcontroller over UART"]

WEB_TOPICS = ["a static page or small site in HTML and CSS", "a responsive layout with CSS grid or flexbox",
              "form validation in plain JavaScript", "a page that fetches JSON from a local API and renders a table "
              "or a chart (canvas or SVG)", "a Node.js HTTP API (express or node:http) with tests",
              "a live-updating page over WebSocket (ws server + browser client)", "a React or Preact component "
              "(htm without a build step, or bundled with esbuild)", "a TypeScript module with types, built with tsc",
              "accessibility fixes (labels, contrast, keyboard navigation)", "a page designed for a 256x144 greyscale "
              "screen (FlipCTL's HTML frontend is drawn by WebKit on the panel)", "DOM events and manipulation",
              "a command-line tool in Node.js", "a JavaScript bug (async/await, closures, `this`, event loop)",
              "a CSS bug (overflow, specificity, stacking, centring)", "unit tests with node:test or jsdom",
              "a browser tool that parses and visualises a log or capture file"]
APP_LANGS = {"Python (a .fap.py script app)": 45, "JavaScript (a .fap.js script app)": 30,
             "Rust (a bundle app on the flipctl-app framework)": 25}
APP_TOPICS = ["a system status screen (CPU, memory, temperatures, battery from /proc and /sys)",
              "a menu with toggles and ranges that Left and Right change", "a log view that follows a command's output",
              "a network tool (ping, a port check, the Wi-Fi list from NetworkManager over D-Bus)",
              "the RGB LEDs in /sys/class/leds/flipper-one:rgb:*", "a timer, stopwatch or clock (drawn on a clock)",
              "a picture the app paints itself (Rust Page::canvas): a graph, a gauge or a meter",
              "a multi-page app with correct Back handling", "a small game or a counter",
              "a USB device lister (/sys/bus/usb/devices)", "a battery monitor (the bq28z620-0 gauge)",
              "a settings screen that saves to a JSON or TOML file in the app's own directory",
              "an app that waits on something (a Python coroutine with app.redraw(), JS promises/timers)",
              "fixing a broken app (keys not handled, rows built as plain dicts, Back or Close wrong, a crash)"]
SYS_LANGS = {"Python": 35, "Rust": 30, "C": 10, "Bash": 15, "Go": 10}
SYS_TOPICS = ["NetworkManager over D-Bus: devices, Wi-Fi access points, connection state",
              "ModemManager over D-Bus: the modem's state and properties",
              "systemd over D-Bus (start/stop/inspect a unit) or writing a service unit (check with systemd-analyze verify)",
              "battery, charger and temperatures from sysfs (bq28z620-0, bq257xx-charger, package-thermal)",
              "the RGB status LEDs in /sys/class/leds/flipper-one:rgb:*",
              "GPIO with the character-device v2 API (libgpiod or gpiocdev), testable without a gpiochip",
              "a protobuf schema for messages to the MCU, with encode/decode code and tests (protoc)",
              "packaging a tool as a .deb (debhelper, dpkg-buildpackage, lintian)",
              "a plugin script with JSON output that a FlipCTL app or the assistant calls",
              "a small daemon serving its own D-Bus interface (zbus in Rust, or dbus-python/Gio in Python)",
              "listening for D-Bus signals (PropertiesChanged) and reacting",
              "reading CPU load and memory from /proc for a status display"]

CODE_CATS = {
    "code_write": (45, "a request to write {lang} code: {topic}. Realistic for a Flipper One user (hacker, "
                       "embedded developer, student). Specific enough to implement and test in one session."),
    "code_fix": (20, "a request where the user pastes {lang} code (include the code in the request, 10-60 "
                     "lines) that has a real bug, a compile error, undefined behaviour or a failing test, about "
                     "{topic}; they describe the symptom, not the fix."),
    "code_explain": (8, "a request to explain or review a {lang} snippet the user pastes (include it, 5-40 "
                        "lines), about {topic}; answering needs no tools."),
    "ros": (22, "a ROS 2 (Lyrical) task in {roslang} ({rosname}): {rostopic}. Concrete package/node names, "
                "message types and behaviour, doable in one session."),
    "ros_question": (5, "a ROS 2 question about {rostopic} (concepts, design choices, setup on a small Linux "
                        "device like the Flipper One, ROS 1 vs 2) that needs no tool, or at most a "
                        "knowledge-base lookup."),
    "web": (16, "a web development request: {webtopic}. HTML, CSS, JavaScript or TypeScript (browser or Node.js); "
                "specific enough to build and check in one session."),
    "flipctl_app": (18, "a request to write or fix a FlipCTL app for the Flipper One's 256x144 panel in {applang}: "
                        "{apptopic}. Concrete about what the screen shows and what the keys do."),
    "flipctl_system": (14, "a Flipper One system-integration task in {syslang}: {systopic}. The kind of code FlipCTL "
                           "and its plugins are made of; concrete and testable in one session."),
    "flipctl_question": (5, "a question about FlipCTL (how apps, manifests, script runtimes, keys, the status bar, "
                            "bundling, the ~/Apps folder or the licensing work), answerable from the FlipCTL docs "
                            "without running anything."),
}
CODE_NOTES = """
Coding environment: Flipper OS (Debian 13 trixie), a root shell in /root. Create projects under
/root/projects/<name>. There is NO internet access (no pip/cargo/npm downloads); use the
standard library and the preinstalled packages. Write files with write_file, change them with
edit_file, and read them with linux_command (cat -n, sed -n). Always build and run or test the
code before saying it works, and show the real output. If the code needs hardware that isn't
attached (I2C, SPI, GPIO, UART, CAN), make it testable with a mock or a simulated input and say
it hasn't been tried on the hardware yet. Keep the final answer short: what was built, where it
is, how to run it, and the test result."""
WEB_NOTES = CODE_NOTES + """
Web: Node.js 20 + npm with global packages (NODE_PATH; no downloads): express, ws, jsdom@26,
typescript (tsc), esbuild, eslint, prettier, react, react-dom, preact, htm. Headless Chromium checks a
page for real: `chromium --headless --no-sandbox --disable-gpu --dump-dom page.html` prints the DOM after
scripts ran; add `--window-size=256,144 --screenshot=out.png` for a screenshot (the panel is 256x144).
Test servers on 127.0.0.1 (start in the background, curl, then stop). Test JavaScript with node --test
or jsdom. Pages must work offline (no CDN links)."""
FLIPCTL_NOTES = CODE_NOTES + """
FlipCTL is the Flipper One's own UI on its 256x144 greyscale panel (Rust + Slint, source MIT,
github.com/flipperdevices/flipctl-slint; a copy is in /opt/flipctl-slint, docs in docs/apps.md).
An app is one file in ~/Apps: an AppImage bundle (`*-aarch64.fap.AppImage`, manifest app.toml) or a
script (`*.fap.py`, `*.fap.js`) whose head carries the manifest as a comment block:
  # /// flipctl
  # name = "Thermals"
  # status = true          (flipctl paints the real 13px status bar over the top of the frame)
  # ///
Other fields: icon, apt (Debian packages it needs), audio, back_leaves, rotate, env, runtime. Folders
under ~/Apps are groups. Never execute a file to find out what it is.
Script apps use the `flipctl` module the Python/JavaScript runtime carries:
  Python: import flipctl; views flipctl.Detail(rows=fn, buttons=[5 labels], fit_gauges=False),
  flipctl.Menu(items=fn), flipctl.Log(lines=fn, title=""); rows from flipctl.pair(label, value, dim),
  rule(), gauge(label, value, percent), text(line, dim), choice(label, value, first, last),
  heading(label, value); menu rows flipctl.item(label, status="", value="", chevrons=0|1|2, first,
  last, dim, tag). @app.on_key handler(key) returns True when it used the key; keys flipctl.Key.UP
  DOWN LEFT RIGHT OK BACK ESCAPE VIEW POWER EDIT RUN PTT (soft keys left to right: ESCAPE VIEW POWER
  EDIT RUN). app.run(every=seconds) or app.run(coroutine) with app.redraw(); other.show() switches
  views; menu.selected is the cursor row; flipctl.wrap(text), flipctl.text_width(text).
  JavaScript: const flipctl = require("flipctl"); flipctl.detail({rows, buttons, fitGauges}),
  flipctl.menu({items}), flipctl.log({lines, title}); app.onKey(key => bool); keys flipctl.Key.Ok,
  .Run, .Back, .Escape, .Up, .Down, .Left, .Right, .View, .Power, .Edit, .Ptt; app.run({every}).
  Always build rows with the constructors, never plain dicts/objects (a missing field crashes Slint).
  Defaults when the handler returns False: Escape closes if the first button is "Close", otherwise
  goes home; Back goes to the background on the first view; Up/Down scroll or move the cursor.
Rust apps: a crate under /opt/flipctl-slint/apps/<name> (copy apps/hello: its Cargo.toml has its own
[workspace], flipctl-app by path, slint 1.17 with backend-winit-wayland + renderer-software; build.rs
is flipctl_app::build::pages(); app.toml). `impl App for X { fn page(&self) -> Page; fn buttons(&self)
-> [&str; 5]; fn key(&mut self, key: Key, ui: &mut Ui) -> bool }` plus optional every()/tick()/close();
flipctl_app::main!(X { .. }). Page::detail(vec![text(..), rule(), pair(..), gauge(..)]),
Page::menu(items), Page::log(title, lines), Page::canvas(picture, texts) (256x144, token colours only,
status bar 13px on top, soft keys 14px at the bottom). Build and test offline: cargo build --offline,
cargo test --offline (`flipctl_pages::shot` renders a page headlessly in tests).
The binary of a framework app is GPL-3.0-only (it links Slint); the source stays MIT.
Checking in this lab (no panel here): `flipctl-run app.fap.py run,run,down,ok,escape` runs a script app
with those key presses on Flipper's real flipctl module and prints every frame as text (`wait:2` waits;
FLIPCTL_RUN_S sets how long it keeps running after the keys). On a real device, copy the file to
~/Apps and it is listed; a Rust app is bundled with tools/appimage/build.sh apps/<name> and pushed with
build_deploy.sh --app <name>.
Hardware in this lab looks like the device: /sys/class/thermal (package-thermal, bigcore0/1,
littlecore, gpu, npu, ddr, bq28z610-0), /sys/class/power_supply/bq28z620-0 (battery gauge, uevent)
and bq257xx-charger, /sys/class/leds/flipper-one:rgb:{eth0,eth1,status}, 8 CPUs (4x A53 + 4x A72).
There is no gpiochip, I2C or SPI bus here: use a mock and say so.
D-Bus: run `flipper-dbus` first; it starts a system bus with NetworkManager (eth0 connected, eth1 no
cable, wlan0 with access points and a saved network), ModemManager (one modem), systemd (units
flipctl, ssh, NetworkManager, ModemManager, bluetooth), logind and UPower mocks. Python: dbus-python
(import dbus) or gi.repository.Gio; Rust: zbus 5; shell: busctl --system. The mocks are simulations:
say the code was tested against mocked services, not the real ones."""
ROS_NOTES = """
ROS 2 environment: Flipper OS is Debian 13, which has no official ROS 2 Lyrical packages, so the
user installed ROS 2 Lyrical Luth from RoboStack (conda packages) in the pixi workspace
/opt/robostack. The shell is non-interactive, so start each command line with
eval "$(pixi shell-hook --manifest-path /opt/robostack)" (that puts ros2, colcon, python3, the
compilers and cmake from the environment on PATH). The Rust client library rclrs is built in the
overlay /opt/ros2_rust_ws (also source /opt/ros2_rust_ws/install/setup.bash for Rust packages;
Rust itself is Debian's rustc/cargo). Rust nodes use rclrs 0.8: Cargo dependencies
rclrs = "0.8" and ros-env = "0.3" (message types come from ros-env, e.g. `use rclrs::*; use
ros_env::*;` then std_msgs::msg::String; no per-message crates), package.xml with build_type
ament_cargo; examples in /opt/rclrs_examples_ws/src/examples/rclrs. Python in the ROS environment
is RoboStack's python3 (3.14), separate from Debian's /usr/bin/python3. colcon is installed. Work in a workspace such as /root/ros2_ws/src. No
internet (no rosdep/pip/cargo downloads). Verify behaviour with the ros2 CLI, e.g. run the node
in the background with a timeout and use `ros2 topic echo --once`, `ros2 service call`,
`ros2 param get`, then stop it."""
EXEC_WORDS = re.compile(r"\b(python3?|pytest|gcc|g\+\+|clang\+?\+?|cc|c\+\+|make|cmake|ninja|cargo|rustc|"
                        r"valgrind|colcon|ros2\s+(run|launch|topic|service|action|param|bag|node|interface)|"
                        r"node|npm|npx|tsc|esbuild|chromium|flipctl-run|go\s+(run|build|test|vet)|"
                        r"bash\s+\S+\.sh|sh\s+\S+\.sh|shellcheck|busctl|protoc|dpkg-buildpackage|lintian|"
                        r"systemd-analyze)\b|\./")
CODE_EXEC_CATS = ("code_write", "code_fix", "ros", "web", "flipctl_app", "flipctl_system")
CAT_NOTES = {"web": "WEB", "flipctl_app": "FLIPCTL", "flipctl_system": "FLIPCTL", "flipctl_question": "FLIPCTL"}


def notes_for(category):
    if category.startswith("ros"):
        return ROS_NOTES
    return {"WEB": WEB_NOTES, "FLIPCTL": FLIPCTL_NOTES}.get(CAT_NOTES.get(category), CODE_NOTES)
_tl = threading.local()


def lang_pick(rng, table):
    names = list(table)
    return rng.choices(names, [table[n]["w"] if isinstance(table[n], dict) else table[n][1] for n in names])[0]


def code_scenarios(url, category, rng, k=5, avoid=()):
    if category not in CODE_CATS:
        return _orig_scenarios(url, category, rng, k, avoid)
    _, spec = CODE_CATS[category]
    lang = lang_pick(rng, LANGS)
    roslang = lang_pick(rng, ROS_LANGS)
    pick = lambda d: rng.choices(list(d), list(d.values()))[0]  # noqa: E731
    spec = spec.format(lang=LANGS[lang]["name"], topic=rng.choice(TOPICS), roslang=roslang,
                       rosname=ROS_LANGS[roslang][0], rostopic=rng.choice(ROS_TOPICS),
                       webtopic=rng.choice(WEB_TOPICS), applang=pick(APP_LANGS), apptopic=rng.choice(APP_TOPICS),
                       syslang=pick(SYS_LANGS), systopic=rng.choice(SYS_TOPICS))
    persona = rng.choice(["an embedded developer", "a student learning to code", "a robotics hobbyist",
                          "a security researcher", "a hardware hacker", "a professional backend developer",
                          "a ROS developer", "someone new to programming", "a maker building a robot",
                          "a web developer", "a Flipper One owner writing their first app",
                          "a FlipCTL contributor", "a Linux systems programmer"])
    covered = ("\nThese requests are ALREADY in the dataset. Do not repeat or paraphrase them:\n" +
               "\n".join(f"- {t[:200]}" for t in avoid) + "\n") if avoid else ""
    env = notes_for(category)
    prompt = (f"{G.TEACHER_NOTES}\n{env}\nWrite {k} diverse, realistic requests that {persona} might type to "
              f"the Flipper One assistant. Each must be {spec}\n{covered}Vary length, tone and detail; never "
              "mention tool names. Return only a JSON list of strings.")
    msg = G.chat(url, [{"role": "user", "content": prompt}], max_tokens=6144, temperature=1.0)
    out = G.extract_json(msg.get("content") or "")
    return [s for s in out if isinstance(s, str) and 8 < len(s) < 4000] if isinstance(out, list) else []


def code_run_in_lab(name, args):
    cat = getattr(_tl, "cat", None)
    if cat not in CODE_CATS or name not in shell_tools.TOOLS:
        return _orig_run_in_lab(name, args)
    ex = LABS["ros" if cat.startswith("ros") else "code"]
    a = dict(args)
    if "timeout_s" in a:
        a["timeout_s"] = min(int(a["timeout_s"]), 600)
    try:
        return json.dumps(shell_tools.call(ex, name, a), ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": "exec_failed", "detail": str(e)[:200]})


def verified_run(messages):
    """True if, after the last write/edit (or file-writing shell command), a build/run/test
    command succeeded. Tool results are matched to calls in order."""
    calls = []
    for i, m in enumerate(messages):
        if m.get("tool_calls"):
            k = i + 1
            for c in m["tool_calls"]:
                while k < len(messages) and messages[k]["role"] != "tool":
                    k += 1
                res = messages[k]["content"] if k < len(messages) else ""
                calls.append((c["function"]["name"], json.loads(c["function"]["arguments"])
                               if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"], res))
                k += 1
    last_write = max([i for i, (n, a, _) in enumerate(calls) if n in ("write_file", "edit_file") or
                      (n == "linux_command" and re.search(r"cat\s*>|tee\s|<<\s*['\"]?EOF", a.get("command", "")))],
                     default=-1)
    for n, a, res in calls[last_write + 1:]:
        if n == "linux_command" and EXEC_WORDS.search(a.get("command", "")):
            try:
                if json.loads(res).get("exit_code") == 0:
                    return True
            except Exception:  # noqa: BLE001
                pass
    return False


def code_rollout(url, category, user_msg, max_calls=None):
    _tl.cat = category
    if category in CODE_CATS:
        # coding work needs more steps and room for whole files
        max_calls = max_calls or {"code_write": 16, "code_fix": 14, "ros": 20, "web": 16, "flipctl_app": 18,
                                  "flipctl_system": 18}.get(category, 6)
    rec, why = _orig_rollout(url, category, user_msg, max_calls)
    if rec is None or category not in CODE_EXEC_CATS:
        return rec, why
    if not verified_run(rec["messages"]):
        return None, "code not built/run successfully after the last change"
    final = rec["messages"][-1]
    if final["role"] != "assistant" or not (final.get("content") or "").strip():
        return None, "no final answer"
    return rec, why


LABS = {}
_orig_scenarios, _orig_run_in_lab, _orig_rollout = G.scenarios, G.run_in_lab, G.rollout


def install():
    G.CATEGORIES.update(CODE_CATS)
    G.MAX_CALLS.update({"code_write": 16, "code_fix": 14, "ros": 20, "code_explain": 3, "ros_question": 3,
                        "web": 16, "flipctl_app": 18, "flipctl_system": 18, "flipctl_question": 3})
    G.MAX_TOKENS.update({"code_write": 8192, "code_fix": 8192, "ros": 8192, "code_explain": 4096,
                         "ros_question": 4096, "web": 8192, "flipctl_app": 8192, "flipctl_system": 8192,
                         "flipctl_question": 4096})
    G.scenarios, G.run_in_lab, G.rollout = code_scenarios, code_run_in_lab, code_rollout
    G.LAB_NOTES = G.LAB_NOTES  # LAN notes still apply to non-coding categories
    # fake RK3576 /proc + /sys for the lab containers (fakehw feeder must be running)
    subprocess.run(["lab/debian/code-lab.sh", "up"], check=True, cwd=ROOT)
    LABS["code"] = shell_tools.PodmanExec("flab-code", cpus="0-7")
    LABS["ros"] = shell_tools.PodmanExec("flab-ros", cpus="0-7")
    # notes the assistant sees in its rollout context for these categories
    G.CATEGORY_NOTES = getattr(G, "CATEGORY_NOTES", {})
    for c in CODE_CATS:
        G.CATEGORY_NOTES[c] = notes_for(c)


if __name__ == "__main__":
    install()
    if "--categories" not in sys.argv:
        sys.argv += ["--categories", ",".join(CODE_CATS)]
    if "--lab" not in sys.argv:
        sys.argv.append("--lab")
    G.main()
