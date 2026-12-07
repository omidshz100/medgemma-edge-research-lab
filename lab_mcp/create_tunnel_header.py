"""Create the dedicated private tunnel header once; never print its value."""
import os
import secrets

from lab_mcp.config import TUNNEL_HEADER_PATH
from lab_mcp.tunnel_auth import read_tunnel_header


def main():
    try:
        fd = os.open(TUNNEL_HEADER_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        read_tunnel_header(TUNNEL_HEADER_PATH)
        print("Private tunnel credential already exists.")
        return
    with os.fdopen(fd, "wb") as handle:
        handle.write(("Bearer " + secrets.token_urlsafe(32)).encode("ascii"))
    print("Private tunnel credential created (not displayed).")


if __name__ == "__main__":
    main()
