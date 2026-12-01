#!/usr/bin/env bash
# Bootstrap the self-contained Aurora toolchain under .tools/ without root.
# Tested on Ubuntu 26.04 x86-64 with network access. Requires: curl, tar,
# dpkg-deb, keytool (from the downloaded JDK), awk.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/.tools"
mkdir -p "$TOOLS"/{debs,root,sbt,home,run,cache,coursier}
cd "$TOOLS"

if [[ ! -x "$TOOLS/root/usr/bin/verilator" ]]; then
  echo "[bootstrap] downloading JDK 21 and Verilator 5.x .debs"
  apt-get download openjdk-21-jdk-headless openjdk-21-jre-headless verilator
  for d in ./*.deb; do dpkg-deb -x "$d" root; done
fi

J="$TOOLS/root/usr/lib/jvm/java-21-openjdk-amd64"
# The Debian JDK links its config to /etc; rewrite absolute symlinks into the
# extracted prefix so the JDK is relocatable.
find "$J" -type l 2>/dev/null | while read -r l; do
  t=$(readlink "$l")
  case "$t" in /*)
    src="$TOOLS/root$t"
    if [ -e "$src" ]; then rm "$l"; cp -L "$src" "$l"; fi ;;
  esac
done
# Build a real truststore from the system CA bundle (the JDK cacerts symlink is
# usually broken in an extracted .deb).
if [ ! -s "$J/lib/security/cacerts" ] || [ -L "$J/lib/security/cacerts" ]; then
  echo "[bootstrap] building JDK truststore"
  rm -rf "$TOOLS/certs" "$TOOLS/cacerts.jks"; mkdir -p "$TOOLS/certs"
  awk 'BEGIN{n=0} /BEGIN CERTIFICATE/{n++; f=sprintf("certs/ca%03d.pem",n)} {print > f}' \
      /etc/ssl/certs/ca-certificates.crt
  for f in certs/*.pem; do
    keytool_cmd="$J/bin/keytool"
    "$keytool_cmd" -importcert -noprompt -alias "$(basename "$f" .pem)" -file "$f" \
      -keystore cacerts.jks -storepass changeit -keypass changeit >/dev/null 2>&1 || true
  done
  rm -f "$J/lib/security/cacerts"; cp cacerts.jks "$J/lib/security/cacerts"
fi

if [[ ! -x "$TOOLS/sbt/bin/sbt" ]]; then
  echo "[bootstrap] downloading sbt 1.10.7"
  curl -Ls -o sbt.tgz https://github.com/sbt/sbt/releases/download/v1.10.7/sbt-1.10.7.tgz
  tar xzf sbt.tgz
fi

echo "[bootstrap] done. Now: source scripts/env.sh && scripts/sbt.sh hw compile"
