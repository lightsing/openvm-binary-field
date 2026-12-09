"""Run the installed Vast CLI with optional API URL and DNS overrides."""

import ipaddress
import os
import socket
import sys


def install_override():
    value = os.environ.get("VAST_CONNECT_IP")
    if not value:
        return
    try:
        address = str(ipaddress.ip_address(value))
    except ValueError:
        raise SystemExit("VAST_CONNECT_IP must be a literal IP address") from None
    resolve = socket.getaddrinfo

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if host in ("console.vast.ai", b"console.vast.ai"):
            return resolve(address, port, family, type, proto, flags | socket.AI_NUMERICHOST)
        return resolve(host, port, family, type, proto, flags)

    socket.getaddrinfo = getaddrinfo


def add_default_url(argv):
    url = os.environ.get("VAST_API_URL")
    options = argv[:argv.index("--")] if "--" in argv else argv
    if url and not any(arg == "--url" or arg.startswith("--url=") for arg in options):
        return [argv[0], "--url", url, *argv[1:]]
    return argv


if __name__ == "__main__":
    install_override()
    sys.argv = add_default_url(sys.argv)
    from vastai.cli.main import main

    sys.exit(main())
