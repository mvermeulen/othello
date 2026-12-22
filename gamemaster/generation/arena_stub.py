#!/usr/bin/env python3
"""`arena` command INSIDE the generation sandbox (standard library only).

The model sees only this stub, never the game master's source code. The stub
asks the harness, over a bind-mounted Unix socket, to run the conformance
self-test on /work/player.py. The harness runs it in a separate sandbox and
sends back the report.

  arena conformance .          rules, API and edge-case positions (fast)
  arena conformance . --full   additionally plays 4 complete games (slower)
"""

import json
import socket
import sys

SOCKET = "/opt/arena/run/selftest.sock"


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if argv[0] != "conformance":
        print(f"arena: unknown command {argv[0]!r}; usage: arena conformance . [--full]", file=sys.stderr)
        return 2
    full = "--full" in argv[1:]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(SOCKET)
    except OSError as e:
        print(f"arena: self-test service unavailable ({e})", file=sys.stderr)
        return 2
    s.sendall((json.dumps({"command": "conformance", "full": full}) + "\n").encode())
    s.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        data = s.recv(65536)
        if not data:
            break
        chunks.append(data)
    try:
        reply = json.loads(b"".join(chunks).decode())
    except ValueError:
        print("arena: invalid reply from self-test service", file=sys.stderr)
        return 2
    sys.stdout.write(reply.get("output", ""))
    sys.stdout.flush()
    return int(reply.get("exit", 2))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
