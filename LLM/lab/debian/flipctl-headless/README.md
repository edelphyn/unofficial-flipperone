# Headless FlipCTL script runtime (lab only)

Flipper's own `flipctl` Python and JavaScript modules (from flipctl-slint, MIT) run unchanged in
the coding lab; only Slint is replaced by this stand-in, which has no window. It feeds scripted
key presses and prints every frame the app draws as text, so a generated app can be run and its
behaviour checked without a panel or a compositor.

    FLIPCTL_KEYS="run,run,down,escape" python3 hello.fap.py   # or: node hello.fap.js
    flipctl-run hello.fap.py run,run,escape                    # same, via the wrapper

Also here: `flipper-dbus` (a system D-Bus with NetworkManager, ModemManager, systemd, logind and
UPower mocks shaped like a Flipper One) and `system-local.conf` (lets the mocks own their names).

Keys: up down left right ok back escape view power edit run ptt, and `wait:SECONDS`.
After the last key the app keeps running for FLIPCTL_RUN_S seconds (default 2), so timers,
`every=` and coroutines get to draw. A frame is printed whenever what is on screen changes:

    === frame 3 [rows] ===
    Hello, Flipper One!
    ----------------
    Presses ......... 2
    Progress [##        ] 20%
    [Close] [] [] [] [Add]
