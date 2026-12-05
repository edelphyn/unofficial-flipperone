#!/usr/bin/env bash
# Builds a signed partial Debian mirror from the .debs apt downloaded into
# /var/cache/apt/archives: suites trixie, trixie-updates, trixie-backports (deb.debian.org/debian)
# and trixie-security (deb.debian.org/debian-security; security.debian.org points here too).
# Every package goes into "trixie main"; the other suites/components exist with empty indexes so
# a stock sources list updates cleanly. Signed with a throwaway lab key (exported for the images).
set -euo pipefail
OUT=${1:?out dir}
ARCH=$(dpkg --print-architecture)
COMPS="main contrib non-free non-free-firmware"
mkdir -p "$OUT/debian" "$OUT/debian-security"
for deb in /var/cache/apt/archives/*.deb; do
  src=$(dpkg-deb -f "$deb" Source | cut -d' ' -f1); [ -n "$src" ] || src=$(dpkg-deb -f "$deb" Package)
  case $src in lib?*) d=${src:0:4} ;; *) d=${src:0:1} ;; esac
  mkdir -p "$OUT/debian/pool/main/$d/$src"; cp "$deb" "$OUT/debian/pool/main/$d/$src/"
done
export GNUPGHOME=$(mktemp -d)
gpg --batch --passphrase '' --quick-gen-key "Flipper lab archive (lab only) <lab@lab.internal>" rsa3072 sign never 2>/dev/null
gpg --export > /srv/lab-archive-keyring.gpg
index() {  # root suite with_packages
  local root=$1 suite=$2 full=$3
  for c in $COMPS; do
    local dir="$root/dists/$suite/$c/binary-$ARCH"; mkdir -p "$dir"
    if [ "$full" = 1 ] && [ "$c" = main ]; then
      (cd "$root" && apt-ftparchive packages pool/main) > "$dir/Packages"
    else : > "$dir/Packages"; fi
    xz -k -f "$dir/Packages"; gzip -k -f "$dir/Packages"
  done
  (cd "$root/dists/$suite" && apt-ftparchive \
     -o APT::FTPArchive::Release::Origin=Debian -o APT::FTPArchive::Release::Label=Debian \
     -o APT::FTPArchive::Release::Suite="$suite" -o APT::FTPArchive::Release::Codename="$suite" \
     -o APT::FTPArchive::Release::Architectures="$ARCH" \
     -o APT::FTPArchive::Release::Components="$COMPS" release . > /tmp/Release && mv /tmp/Release Release)
  gpg --batch --yes --clearsign -o "$root/dists/$suite/InRelease" "$root/dists/$suite/Release"
  gpg --batch --yes -abs -o "$root/dists/$suite/Release.gpg" "$root/dists/$suite/Release"
}
index "$OUT/debian" trixie 1
index "$OUT/debian" trixie-updates 0
index "$OUT/debian" trixie-backports 0
index "$OUT/debian-security" trixie-security 0
echo "mirror: $(ls "$OUT"/debian/pool/main/*/*/*.deb | wc -l) packages, $(du -sh "$OUT" | cut -f1)"
