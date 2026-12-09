# Delphyn v0.2: coding knowledge

Draft, 2026-12-09.

## 1. What FlipCTL is built with (checked 2026-12-09)

From Flipper's own pages (docs.flipper.net/one/cpu-software/flipctl, the FlipCTL blog post of 2026-06-18, and
github.com/flipperdevices/flipctl):

- FlipCTL is "a lightweight GUI framework" for embedded/headless Linux: a system daemon with a plugin
  architecture. Plugins wrap CLI tools and services (examples: ping, nmap, traceroute, nginx status, iptables,
  disk manager). It works with systemd and with NetworkManager or systemd-networkd.
- The interface is "currently built using HTML and JavaScript", rendered by a headless WebKit instance directly
  on DRM (no Xorg or Wayland). The docs say a TUI "may be built using React + Ink", and the web UI and desktop
  app can share one React codebase.
- Plugins can be written in Python, Bash, Rust, Node.js or Go.
- **Slint is not mentioned** anywhere in Flipper's FlipCTL docs, blog or repository. Rust appears only as a
  plugin language. The architecture is marked "under development", and the repository has no license file yet.

So v0.2 covers Rust (plugins, system tools) and HTML/JS/React (the FlipCTL front end) as core, and Slint as a
secondary topic (a Rust GUI toolkit used on embedded Linux; its docs are MIT-licensed). This will be re-checked
before data generation, since the stack may change.

## 2. Topics

| Area | Depth | What the model should be able to do |
|---|---|---|
| C for Linux | core | system calls, files, processes, signals, sockets, threads, `poll`/`epoll`, serial (`termios`), GPIO (`libgpiod`), I²C/SPI (`/dev/i2c-*`, `spidev`), netlink, build with make/CMake/Meson, debugging with gdb/valgrind/sanitizers |
| Rust | core | ownership/borrowing, error handling, cargo, `std`, async (tokio), serde, clap, nix/rustix, embedded-hal/linux-embedded-hal, cross-compiling for aarch64, FlipCTL-style CLI wrappers |
| FlipCTL front end | core | HTML/CSS/JS, React, Ink (TUI), talking to a local daemon API, small-screen (256×144, grayscale) UI patterns |
| Python, Bash, Go | core | the other FlipCTL plugin languages; scripting the device |
| On-device LLMs | core | llama.cpp/ggml (building, GGUF, quantization, server API, context and memory), running models like Delphyn, prompt formats, RAG packs (`RAG.md`) |
| Linux system | core | systemd units, udev rules, device tree overlays (reading), kernel modules (out-of-tree basics), Debian packaging |
| Networking | core | sockets, TCP/IP, DNS, DHCP, HTTP/TLS, Wi-Fi (nl80211, wpa_supplicant), nftables, libpcap, Scapy, ip/iw/nmcli |
| Radio/SDR code | secondary | librtlsdr/SoapySDR, GNU Radio basics, decoding with rtl_433, APRS/AX.25 libraries |
| ROS 2 | secondary | nodes, topics, services, launch files, rclcpp/rclpy, colcon |
| Slint | secondary | `.slint` UI language, Rust/C++ bindings, embedded Linux backends |

## 3. Training data

- **Execution-checked tasks**: the teacher (gpt-oss-120b) writes tasks and solutions in C, Rust, Python,
  Bash, Go and JS; each solution is compiled and tested in the lab container (aarch64 where it matters); only
  passing ones are kept. Failing ones get one repair round; the repaired version must pass.
- **Exercises with tests**: Exercism tracks (MIT) for C, Rust, Go, JS, Python, Bash.
- **Seeds from real code**: permissively licensed code (The Stack v2 / CommitPack filtered to MIT/Apache/BSD
  and the relevant languages) as starting points for "explain this", "fix this bug", "add a feature"
  examples, with the license kept per file.
- **Docs-grounded Q&A**: questions generated from the `code` pack with citations (`RAG.md` §7).
- **teach mode**: step-by-step explanations of the same tasks (why each line, how to build and test).

## 4. Testing

Held-out execution-checked tasks per language (pass@1, compile rate), explanation accuracy judged by a second
model, and Flipper-specific tasks (a FlipCTL-style plugin, a GPIO/I²C tool, a llama.cpp server client).
