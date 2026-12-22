"""Runs INSIDE the generation sandbox (standard library only).

The sandbox has no network (bwrap --unshare-net): only its own loopback.
This relay listens on 127.0.0.1:<port> inside the sandbox and forwards each
connection to a Unix socket that the harness bind-mounts in; the harness
forwards that socket to Ollama on the host. Nothing else is reachable.

Usage: python3 inner_relay.py HOST:PORT UNIX_SOCKET -- COMMAND [ARGS...]
Starts the relay, runs COMMAND, and exits with its exit code.
"""

import socket
import subprocess
import sys
import threading


def _pump(src: socket.socket, dst: socket.socket, done: threading.Event) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        done.set()


def _handle(client: socket.socket, unix_path: str) -> None:
    upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        upstream.connect(unix_path)
    except OSError:
        client.close()
        return
    a, b = threading.Event(), threading.Event()
    threading.Thread(target=_pump, args=(client, upstream, a), daemon=True).start()
    threading.Thread(target=_pump, args=(upstream, client, b), daemon=True).start()
    a.wait()
    b.wait()
    client.close()
    upstream.close()


def _serve(host: str, port: int, unix_path: str, ready: threading.Event) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(64)
    ready.set()
    while True:
        client, _ = server.accept()
        threading.Thread(target=_handle, args=(client, unix_path), daemon=True).start()


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    host, port = argv[0].rsplit(":", 1)
    ready = threading.Event()
    threading.Thread(target=_serve, args=(host, int(port), argv[1], ready), daemon=True).start()
    if not ready.wait(5):
        print("relay failed to start", file=sys.stderr)
        return 2
    return subprocess.call(argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
