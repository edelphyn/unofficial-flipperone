#!/usr/bin/env python3
"""Delphyn v0.2: real output of Linux and security commands, captured in an isolated lab (user, 2026-12-09: the
models must know basic Linux commands and security tools such as nmap).

The lab is a podman network with NO internet (--internal) and four containers from tools/lab/Containerfile.sec
(Debian 13 + tools, image localhost/flab-sec):
  scanner  10.89.77.5   where every command runs (NET_RAW/NET_ADMIN inside its own namespace only)
  web      10.89.77.10  nginx on 80 and 443 (self-signed certificate for lab-web.example)
  ssh      10.89.77.20  OpenSSH on 22 (lab-only test account "test" with a weak password) + a listener on 8080
  quiet    10.89.77.30  nothing listening (filtered/closed results)
Every target is ours and lives only inside this network, so scans and password tests are authorized by construction.
Output: data/v02/lab/commands.jsonl {id, group, cmd, output (trimmed), exit, seconds}. Prints "done lab".
The training generators use these as real results to explain (do mode) or teach from (teach mode).

Usage: envs/train/bin/python scripts/v02/lab_commands.py [--only nmap,linux,...] [--keep]
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data/v02/lab/commands.jsonl"
IMAGE = "localhost/flab-sec:latest"
NET, SUB = "flab-net", "10.89.77"
SCAN, WEB, SSH, QUIET = f"{SUB}.5", f"{SUB}.10", f"{SUB}.20", f"{SUB}.30"
NAMES = {"scanner": SCAN, "web": WEB, "ssh": SSH, "quiet": QUIET}

WEB_START = r"""set -e
mkdir -p /etc/nginx/ssl
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=lab-web.example" \
  -keyout /etc/nginx/ssl/k.pem -out /etc/nginx/ssl/c.pem 2>/dev/null
cat > /etc/nginx/sites-enabled/default <<'NG'
server { listen 80 default_server; root /var/www/html; server_name lab-web.example; }
server { listen 443 ssl default_server; ssl_certificate /etc/nginx/ssl/c.pem; ssl_certificate_key /etc/nginx/ssl/k.pem;
         root /var/www/html; server_name lab-web.example; }
NG
echo '<html><head><title>Lab web server</title></head><body>It works.</body></html>' > /var/www/html/index.html
nginx -g 'daemon off;'"""
SSH_START = r"""set -e
useradd -m -s /bin/bash test && echo 'test:sunshine' | chpasswd
mkdir -p /run/sshd && ssh-keygen -A >/dev/null
(while true; do ncat -l 8080 -k -c 'echo "HTTP/1.0 200 OK"; echo; echo lab-api' ; done) &
/usr/sbin/sshd -D -o PasswordAuthentication=yes"""
SCAN_PREP = r"""printf '123456\npassword\nqwerty\nletmein\nsunshine\nwinter2024\n' > /root/words.txt
printf 'admin\nroot\ntest\n' > /root/users.txt
H=$(openssl passwd -6 -salt labsalt sunshine); echo "alice:$H:19700:0:99999:7:::" > /root/shadow.lab
echo "alice:x:1001:1001::/home/alice:/bin/bash" > /root/passwd.lab
printf '5f4dcc3b5aa765d61d8327deb882cf99\n0d107d09f5bbe40cade3de5c71e9e9b7\n' > /root/hashes.txt
echo 'top secret notes' > /root/secrets.txt
gpg --batch --yes --passphrase labpass -c -o /root/secrets.txt.gpg /root/secrets.txt 2>/dev/null
dd if=/dev/urandom of=/root/image.iso bs=1M count=4 2>/dev/null; (cd /root && sha256sum image.iso > SHA256SUMS)
true"""

C = []  # (group, command)


def add(group, *cmds):
    C.extend((group, c) for c in cmds)


add("linux",
    "ss -tulpn", "ip addr", "ip route", "df -h", "free -h", "uname -a", "ps aux --sort=-%mem | head -n 8",
    "find /etc -name '*.conf' -size +4k", "grep -rn 'PermitRootLogin' /etc/ssh/", "grep -rin 'listen' /etc/nginx 2>/dev/null | head",
    "ls -l /root", "chmod u+x /root/secrets.txt && ls -l /root/secrets.txt", "dpkg -S /usr/bin/nmap", "du -sh /usr/share/* 2>/dev/null | sort -h | tail -n 5",
    "cd /root && sha256sum -c SHA256SUMS", "gpg --batch --passphrase labpass -c -o /root/secrets.txt.gpg /root/secrets.txt && ls -l /root/secrets.txt.gpg && file /root/secrets.txt.gpg",
    "tar czf /root/etc-backup.tar.gz /etc 2>&1 | tail -n 2; ls -lh /root/etc-backup.tar.gz", "id; whoami; hostname",
    "cat /etc/os-release | head -n 4", "lsof -i 2>/dev/null | head || echo 'lsof is not installed'")
for name, ip in (("web", WEB), ("ssh", SSH), ("quiet", QUIET)):
    add("network", f"ping -c 3 {ip}", f"traceroute -n {ip}", f"nc -zv -w 2 {ip} 22 80 443 8080")
add("network", f"curl -I http://{WEB}/", f"curl -sk -o /dev/null -w '%{{http_code}} %{{ssl_verify_result}}\\n' https://{WEB}/",
    f"curl -v http://{SSH}:8080/ 2>&1 | head -n 20", f"mtr -r -c 3 -n {WEB}")
add("tls", f"echo | openssl s_client -connect {WEB}:443 2>/dev/null | openssl x509 -noout -subject -issuer -dates",
    f"echo | openssl s_client -connect {WEB}:443 -servername lab-web.example 2>&1 | head -n 25", f"sslscan {WEB}:443",
    "openssl req -x509 -newkey rsa:4096 -keyout /root/key.pem -out /root/cert.pem -days 365 -nodes -subj '/CN=flipper.local' 2>&1 | tail -n 2; openssl x509 -in /root/cert.pem -noout -subject -dates")
add("nmap", f"nmap -sn {SUB}.0/24", f"nmap {WEB}", f"nmap {SSH}", f"nmap {QUIET}", f"nmap -Pn {QUIET}",
    f"nmap -sV {WEB}", f"nmap -sV -p 22,8080 {SSH}", f"nmap -p- --min-rate 2000 {SSH}", f"nmap -sU --top-ports 20 {WEB}",
    f"nmap -A {WEB}", f"nmap -O {SSH}", f"nmap -sS {WEB}", f"nmap -sT {WEB}", f"nmap --script ssl-cert -p 443 {WEB}",
    f"nmap --script http-title -p 80 {WEB}", f"nmap --script ssh-auth-methods -p 22 {SSH}", f"nmap --top-ports 100 {SUB}.0/24",
    f"nmap -sV -oA /root/scan {WEB} >/dev/null && ls /root/scan.* && head -n 20 /root/scan.nmap", f"nmap -F -T4 {SUB}.10-30")
add("capture",
    f"(timeout 6 tcpdump -i eth0 -c 12 -nn port 80 &) ; sleep 1; curl -s http://{WEB}/ >/dev/null; sleep 4",
    f"timeout 6 tcpdump -i eth0 -c 10 -nn -w /root/web.pcap port 80 & sleep 1; curl -s http://{WEB}/ >/dev/null; curl -s http://{WEB}/missing >/dev/null; wait; ls -l /root/web.pcap",
    "tshark -r /root/web.pcap 2>/dev/null | head -n 15", "tshark -r /root/web.pcap -Y http.request 2>/dev/null",
    "tshark -r /root/web.pcap -q -z conv,tcp 2>/dev/null")
add("scan-other", f"arp-scan --localnet --interface eth0", f"masscan -p1-1000 {SSH} --rate 1000 --wait 2 2>&1 | tail -n 5")
add("passwords",
    "unshadow /root/passwd.lab /root/shadow.lab > /root/lab.hashes; john --wordlist=/root/words.txt /root/lab.hashes 2>&1 | tail -n 6; john --show /root/lab.hashes",
    "hashcat -m 0 -a 0 --force /root/hashes.txt /root/words.txt 2>&1 | tail -n 25",
    f"hydra -l test -P /root/words.txt -t 4 ssh://{SSH} 2>&1 | tail -n 6")
add("firewall", "nft list ruleset", "nft add table inet lab && nft add chain inet lab input '{ type filter hook input priority 0; policy accept; }' && nft add rule inet lab input tcp dport 22 ip saddr 10.89.77.0/24 accept && nft list ruleset",
    "iptables -L -n -v", "ufw status verbose", "fail2ban-client status 2>&1")
add("audit", "lynis audit system --quick --no-colors 2>&1 | tail -n 60", "chkrootkit -q 2>&1 | head -n 20")

# second batch (2026-12-10): more everyday Linux work and tool variants
add("linux2",
    "mkdir -p /root/demo/logs && touch /root/demo/a.txt /root/demo/b.log && ls -la /root/demo",
    "cp -v /etc/hosts /root/demo/ && mv -v /root/demo/hosts /root/demo/hosts.bak && ls /root/demo",
    "rm -v /root/demo/b.log", "ln -s /etc/os-release /root/demo/release && ls -l /root/demo/release",
    "stat /etc/passwd", "file /bin/ls /etc/passwd /root/image.iso", "wc -l /etc/passwd /etc/group",
    "head -n 5 /etc/passwd", "tail -n 3 /etc/group", "cut -d: -f1,7 /etc/passwd | head",
    "sort /etc/shells | uniq", "awk -F: '$3 >= 1000 {print $1}' /etc/passwd",
    "sed -n '1,5p' /etc/services", "grep -c '^#' /etc/services", "diff /etc/hosts /root/demo/hosts.bak && echo same",
    "find / -xdev -perm -4000 -type f 2>/dev/null | head", "find /var/log -type f -mmin -60 2>/dev/null | head",
    "find /root -name '*.txt' -exec ls -l {} \\;", "xargs --version | head -n 1",
    "chmod 640 /root/demo/a.txt && stat -c '%A %a %U:%G %n' /root/demo/a.txt",
    "chown nobody:nogroup /root/demo/a.txt && ls -l /root/demo/a.txt", "umask",
    "useradd -m -s /bin/bash bob && id bob && getent passwd bob", "groups root", "passwd -S root",
    "ps -ef | head -n 6", "pgrep -a nginx || echo 'no nginx on this host'", "top -b -n 1 | head -n 12",
    "sleep 300 & echo started $!; jobs -l; kill %1; sleep 1; jobs -l", "nice -n 10 sleep 1 && echo done", "uptime",
    "env | grep -E '^(PATH|HOME|SHELL)='", "echo $PATH | tr ':' '\\n'", "which nmap tcpdump openssl",
    "tar tzf /root/etc-backup.tar.gz | head -n 5", "gzip -k /root/demo/a.txt && ls -l /root/demo/",
    "zip --version 2>&1 | head -n 1 || echo 'zip is not installed'", "dd if=/dev/zero of=/root/zero.img bs=1M count=10 2>&1",
    "lsblk 2>&1 | head", "mount | head -n 5", "cat /proc/cpuinfo | grep -m1 'model name'", "nproc",
    "date -u; date +%s", "cal 2>/dev/null || echo 'cal is not installed'", "history | tail -n 3; echo 'history is per interactive shell'",
    "apt list --installed 2>/dev/null | grep -E '^(nmap|openssl|tcpdump)/'", "apt-cache policy nmap | head -n 4",
    "dpkg -L ncat | head", "man -f nmap tcpdump", "openssl rand -hex 16", "base64 /root/secrets.txt | base64 -d",
    "md5sum /root/secrets.txt; sha1sum /root/secrets.txt; sha256sum /root/secrets.txt")
add("network2",
    "ip -br addr", "ip -s link show eth0", "ip neigh", "ss -tan state established", "ss -s",
    f"curl -sI https://{WEB}/ -k | head -n 5", f"curl -s http://{WEB}/ | head -n 3", f"curl -o /dev/null -s -w 'time %{{time_total}}s\\n' http://{WEB}/",
    f"wget -q -O - http://{WEB}/ | head -n 2", f"wget --spider -S http://{WEB}/missing 2>&1 | tail -n 4",
    f"ncat -v -w 2 {SSH} 22 </dev/null 2>&1 | head -n 4", f"echo 'GET / HTTP/1.0\\r\\n\\r\\n' | ncat {WEB} 80 | head -n 6",
    f"socat - TCP:{SSH}:8080 </dev/null 2>&1 | head", f"ssh -o BatchMode=yes -o StrictHostKeyChecking=no test@{SSH} true 2>&1 | tail -n 2",
    f"ssh-keyscan -t ed25519 {SSH} 2>/dev/null", "ssh-keygen -t ed25519 -N '' -f /root/.ssh/id_lab -q && ls -l /root/.ssh/",
    f"dig +short lab-web.example @{WEB} 2>&1 | head -n 3", f"host {WEB} 2>&1 | head -n 2", "cat /etc/resolv.conf")
add("nmap2", f"nmap -p 22,80,443,8080 {SUB}.10-30", f"nmap -sC -p 80,443 {WEB}", f"nmap -sV --version-light {SSH}",
    f"nmap --reason {QUIET}", f"nmap -n -T4 -F {SUB}.0/24", f"nmap -sn -PR {SUB}.0/24", f"nmap --open -p- --min-rate 2000 {WEB}",
    f"nmap -sV -oX - -p 22 {SSH} | head -n 20", f"nmap --script banner -p 22,8080 {SSH}", f"nmap -6 ::1 2>&1 | tail -n 4",
    f"nmap --traceroute -p 80 {WEB}", f"nmap -iL /dev/stdin <<< '{WEB} {SSH}' -p 22,80")
add("tls2", f"openssl s_client -connect {WEB}:443 -tls1_2 </dev/null 2>&1 | grep -E 'Protocol|Cipher' | head -n 4",
    f"openssl s_client -connect {WEB}:443 </dev/null 2>/dev/null | openssl x509 -noout -fingerprint -sha256",
    "openssl x509 -in /root/cert.pem -noout -text | head -n 15", "openssl genpkey -algorithm ed25519 -out /root/ed.pem && openssl pkey -in /root/ed.pem -pubout",
    "openssl req -new -key /root/key.pem -subj '/CN=flipper.local' -out /root/req.csr && openssl req -in /root/req.csr -noout -subject",
    "openssl enc -aes-256-cbc -pbkdf2 -salt -in /root/secrets.txt -out /root/secrets.enc -pass pass:labpass && openssl enc -d -aes-256-cbc -pbkdf2 -in /root/secrets.enc -pass pass:labpass",
    "gpg --batch --passphrase labpass -d /root/secrets.txt.gpg 2>&1")
add("capture2", f"timeout 6 tcpdump -i eth0 -nn -c 6 'tcp port 22' & sleep 1; ncat -w 2 {SSH} 22 </dev/null >/dev/null 2>&1; wait",
    f"timeout 5 tcpdump -i eth0 -nn -c 4 icmp & sleep 1; ping -c 2 {WEB} >/dev/null; wait",
    "tcpdump -r /root/web.pcap -nn 2>/dev/null | head -n 8", "tcpdump -r /root/web.pcap -A -nn 'tcp[tcpflags] & tcp-push != 0' 2>/dev/null | head -n 20",
    "tshark -r /root/web.pcap -T fields -e ip.src -e ip.dst -e http.request.uri -Y http.request 2>/dev/null",
    "tshark -r /root/web.pcap -q -z http,tree 2>/dev/null | head -n 20")


# Containers share the host's kernel: its release and build strings (which can name the host's OS) are replaced by a
# stock Debian 13 kernel's, and any output still naming the host is refused. Everything host-specific is read at run
# time (uname, /etc/os-release, host and user name, the private publish deny list), never written in this file.
HOST_K = [subprocess.run(["uname", a], capture_output=True, text=True).stdout.strip() for a in ("-r", "-v")]
DEB_K = ["6.12.57+deb13-amd64", "#1 SMP PREEMPT_DYNAMIC Debian 6.12.57-1 (2025-11-05)"]


def host_words():
    import getpass
    import socket
    words = {socket.gethostname().split(".")[0], getpass.getuser()}
    base = re.match(r"[\d.]+", HOST_K[0] or "")
    words |= set(re.findall(r"[A-Za-z]{4,}", HOST_K[0][base.end():] if base else ""))  # e.g. a vendor kernel tag
    try:
        osr = dict(l.strip().split("=", 1) for l in open("/etc/os-release") if "=" in l)
        words |= {v.strip('"') for k, v in osr.items() if k in ("ID", "NAME", "VARIANT_ID", "PRETTY_NAME")}
    except OSError:
        pass
    words = {w for w in words if w and w.lower() not in ("debian", "linux", "amd64", "generic")}
    pats = [r"\b" + re.escape(w) + r"\b" for w in sorted(words)]
    deny = Path.home() / ".config/flipper-publish/deny_patterns"  # private, outside the repo
    if deny.exists():
        pats += [l.strip() for l in deny.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return re.compile("(?i)" + "|".join(pats)) if pats else None


HOST_RX = host_words()
_BASE = re.match(r"[\d.]+", HOST_K[0] or "")
KREL_RX = re.compile(r"\b" + re.escape(_BASE.group(0)) + r"-[\w.+-]*") if _BASE and "deb" not in HOST_K[0] else None


def scrub(text):
    for h, d in zip(HOST_K, DEB_K):
        if h:
            text = text.replace(h, d)
    if KREL_RX:  # shortened forms of the host kernel release (some tools cut or reformat it)
        text = KREL_RX.sub(DEB_K[0], text)
    if HOST_RX and HOST_RX.search(text):
        raise ValueError(f"host name left in output: {HOST_RX.search(text).group(0)!r}")
    return text


def sh(cmd, timeout=600, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"{' '.join(cmd[:5])}: {(p.stderr or p.stdout).strip()[-300:]}")
    return p


def up():
    if sh(["podman", "network", "exists", NET], check=False).returncode:
        sh(["podman", "network", "create", "--internal", "--subnet", f"{SUB}.0/24", NET])
    for name, ip, start, caps in (("web", WEB, WEB_START, []), ("ssh", SSH, SSH_START, []),
                                  ("quiet", QUIET, "sleep infinity", []),
                                  ("scanner", SCAN, "sleep infinity", ["--cap-add", "NET_RAW", "--cap-add", "NET_ADMIN"])):
        sh(["podman", "rm", "-f", f"lab-{name}"], check=False)
        sh(["podman", "run", "-d", "--name", f"lab-{name}", "--hostname", f"lab-{name}", "--network", NET, "--ip", ip,
            *caps, IMAGE, "bash", "-c", start])
    sh(["podman", "exec", "lab-scanner", "bash", "-c", SCAN_PREP])
    time.sleep(5)  # nginx and sshd start
    if sh(["podman", "exec", "lab-scanner", "curl", "-s", "--max-time", "1", "https://example.com"], check=False).returncode == 0:
        down()
        sys.exit("the lab network reaches the internet: refusing to run")
    # a small capture of lab web traffic for the tcpdump -r / tshark -r examples
    sh(["podman", "exec", "lab-scanner", "bash", "-c", f"timeout 6 tcpdump -i eth0 -w /root/web.pcap 'tcp port 80' "
        f"2>/dev/null & sleep 1; curl -s http://{WEB}/ >/dev/null; curl -s http://{WEB}/missing >/dev/null; wait; true"])


def down():
    for name in NAMES:
        sh(["podman", "rm", "-f", "-t", "1", f"lab-{name}"], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of groups")
    ap.add_argument("--keep", action="store_true", help="leave the lab running")
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["cmd"] for l in open(OUT)} if OUT.exists() else set()
    todo = [(g, c) for g, c in C if (not a.only or g in a.only.split(",")) and c not in done]
    print(f"{len(C)} commands; {len(done)} captured; {len(todo)} to run", flush=True)
    up()
    try:
        with open(OUT, "a") as f:
            for n, (g, c) in enumerate(todo, 1):
                t = time.time()
                try:
                    p = sh(["podman", "exec", "lab-scanner", "bash", "-c", c], timeout=300, check=False)
                    out, code = (p.stdout + p.stderr), p.returncode
                except subprocess.TimeoutExpired:
                    out, code = "(timed out after 300 s)", 124
                try:
                    out = scrub(out)
                except ValueError as e:
                    print(f"[lab {n}/{len(todo)}] {g}: {c[:70]} -> SKIPPED ({e})", flush=True)
                    continue
                if len(out) > 20000:
                    out = out[:10000] + "\n[... output trimmed ...]\n" + out[-8000:]
                rec = {"id": f"lab-{len(done) + n:04d}", "group": g, "cmd": c, "output": out, "exit": code,
                       "seconds": round(time.time() - t, 1), "hosts": NAMES}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[lab {n}/{len(todo)}] {g}: {c[:70]} -> exit {code}, {len(out)} chars", flush=True)
    finally:
        if not a.keep:
            down()
    print("done lab", flush=True)


if __name__ == "__main__":
    main()
