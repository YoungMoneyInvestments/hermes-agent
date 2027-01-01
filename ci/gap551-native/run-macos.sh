#!/bin/bash
set -euo pipefail
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_OS:-}" == macOS && "$(uname -s)" == Darwin ]]
fixture_dir="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$1" && pwd -P)"
python="$2"
node="$(command -v node)"
[[ -x "$python" && -x "$node" && -x /usr/bin/sandbox-exec ]]
verify_candidate() {
  [[ "$(git -C "$repo" rev-parse HEAD)" == 7ebd904852c2ffd069a88a15ffd5ab238a9d4f4a ]]
  [[ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]
}
verify_candidate
# Chromium's native singleton socket must fit in Darwin's sockaddr_un.
stage="$(mktemp -d /private/tmp/gap551-native.XXXXXXXX)"
stage="$(cd "$stage" && pwd -P)"
mkdir -p "$stage/home" "$stage/tmp"
cat > "$stage/gap551.sb" <<'SBPL'
(version 1)
(allow default)
(deny network*)
(allow network-bind (local tcp "localhost:*"))
(allow network-inbound (local tcp "localhost:*"))
(allow network-outbound (remote tcp "localhost:*"))
(allow network-bind (local unix-socket (subpath (param "STAGE"))))
(allow network-inbound (local unix-socket (subpath (param "STAGE"))))
(allow network-outbound (remote unix-socket (subpath (param "STAGE"))))
(deny file-write*)
(allow file-write* (subpath (param "STAGE")) (literal "/dev/null"))
(deny file-write* (regex #"/[.]env$" #"/[.]op[.]env$"))
SBPL
isolated() {
  /usr/bin/sandbox-exec -D "STAGE=$stage" -f "$stage/gap551.sb" \
    /usr/bin/env -i GITHUB_ACTIONS=true RUNNER_OS=macOS \
    HOME="$stage/home" TMPDIR="$stage/tmp" LANG=en_US.UTF-8 \
    PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"
}
# Prove the exact Seatbelt policy before starting Electron. TEST-NET should be
# refused immediately by the sandbox rather than making a TCP request.
isolated "$python" -B -c '
import errno, os, socket, tempfile
with socket.socket() as server:
    server.bind(("127.0.0.1", 0))
    server.listen()
    with socket.create_connection(server.getsockname(), timeout=2):
        pass
with socket.socket() as outside:
    outside.settimeout(2)
    status = outside.connect_ex(("192.0.2.1", 9))
    assert status in {errno.EACCES, errno.EPERM}, status
with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
    address = os.path.join(directory, "SingletonSocket")
    assert len(os.fsencode(address)) < 104, address
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(address)
        server.listen()
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(address)
print("PASS loopback, staged Unix socket and denied outward TCP")
'
isolated /usr/bin/env DEBUG=pw:browser "$node" "$fixture_dir/bots-native.mjs" "$repo" "$stage" "$python"
verify_candidate
