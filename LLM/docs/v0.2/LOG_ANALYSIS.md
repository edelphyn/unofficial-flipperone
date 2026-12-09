# Delphyn v0.2: analyzing logs and radio data

Draft, 2026-12-09.

## 1. What it covers

Data a Flipper One is likely to have or capture:

- **System logs**: journald/syslog, `dmesg`/kernel, auth (`sshd`, `sudo`, PAM), systemd units, package
  managers, cron.
- **Network logs and captures (as text)**: NetworkManager, wpa_supplicant/hostapd, DHCP/DNS (dnsmasq), nginx
  and other web-server logs, firewall (nftables/iptables) logs, `tcpdump -r` text, Zeek and Suricata EVE JSON,
  nmap output, `iw`/`nmcli` scans, Bluetooth (`btmon`, `bluetoothctl`) output.
- **Radio data (decoded)**: rtl_433 JSON (sensors, remotes, tire pressure), APRS packets (APRS-IS or TNC text),
  ADS-B (`dump1090` SBS/JSON), AIS (NMEA), POCSAG/FLEX pager decodes, Flipper Zero `.sub`/`.nfc`/`.ir` files,
  rtl_power/spectrum CSV summaries, Meshtastic/LoRa packet logs.
- **Hardware/bus captures**: UART console logs, I²C/SPI decoder output (e.g., sigrok), CAN (`candump`).

The model explains what the data shows, finds anomalies (failed logins, scans, crashes, misconfigurations,
unknown devices, interference), builds timelines, and says what to check next. It doesn't run anything; in
*do* mode it gives the commands to run.

## 2. A new chat per log

Every log analysis starts a fresh conversation, so earlier chat doesn't use up context. The runtime opens it
with a fixed log-analysis system prompt, the user's question ("why does Wi-Fi drop?"), metadata (file name,
size, line count, time span, source type if known) and the log or its first chunk.

## 3. Chunking with running summaries

If question + log + answer room fits the context budget, it goes in one pass. Otherwise:

1. **Pre-process** (runtime, no model): normalize timestamps; collapse repeated lines into one with a count
   ("×523, 10:02:11-10:09:40"); drop empty lines; keep original line numbers.
2. **Split** on line boundaries into chunks of about 50-60% of the context, with a small overlap (a few
   lines) so an event at a boundary isn't cut.
3. **Pass i** sees: the question, the running summary so far, and chunk i ("chunk 3 of 7, lines 4,201-6,300").
   It returns an updated summary in a fixed structure:
   - timeline (time, line refs, event);
   - entities (hosts/IPs/MACs, users, services, devices/call signs) with counts;
   - findings (severity, evidence line refs, confidence);
   - open questions (what a later chunk might confirm);
   - noise seen (normal patterns, so they aren't re-reported).
   The summary has a hard size cap (e.g., 1,000 tokens on 8 GB devices), oldest low-severity items dropped
   first.
4. **Final pass** sees the question and the final summary (plus the few most important original lines, quoted
   by line number) and writes the answer.

The user sees progress ("reading part 3 of 7") and can stop early.

## 4. Training data

- **Real logs from the lab**: scripted scenarios in the lab containers (services, clients and attacks run for
  real: SSH brute force, port scans, DHCP exhaustion, Wi-Fi deauth seen by hostapd, failing disks via fault
  injection, misconfigured units, DNS failures). Because the scenarios are scripted, the true answer is known
  and checks don't depend on a model's opinion.
- **Radio data**: decoder output generated from known inputs (synthetic packets and test signals run through
  the real decoders), plus the formats' documentation.
- **Chunked examples**: each long scenario is cut into the exact chunk format of §3, and the teacher writes the
  running summaries; a check confirms that every finding in the final answer cites lines that contain it.
- Open log datasets marked trainable in `DATASETS.md` §7 add variety.

## 5. Testing

Held-out scenarios (never trained on): finding recall (planted events found), false findings, line-reference
accuracy, and the same answer quality whether a log is read in one pass or in chunks.
