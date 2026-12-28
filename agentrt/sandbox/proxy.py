"""Allow-listing HTTPS proxy, used only while dependencies are installed.

Runs in its own container as `python -c <this file> host [host ...]`, so it uses
the standard library only. It tunnels CONNECT host:443 for the listed hosts and
answers 403 to everything else.
"""

import asyncio
import sys

PORT = 3128


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


async def handle(reader, writer, allowed):
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        method, target, _ = head.split(b"\r\n", 1)[0].decode("ascii").split(" ")
        host, _, port = target.rpartition(":")
        if method != "CONNECT" or port != "443" or host.lower() not in allowed:
            print(f"denied {method} {target}", flush=True)
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        upstream_reader, upstream_writer = await asyncio.wait_for(asyncio.open_connection(host, 443), 20)
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await asyncio.gather(pipe(reader, upstream_writer), pipe(upstream_reader, writer))
    except Exception as exc:
        print(f"failed: {type(exc).__name__}: {exc}", flush=True)
        writer.close()


async def main():
    allowed = {host.lower() for host in sys.argv[1:]}
    server = await asyncio.start_server(lambda r, w: handle(r, w, allowed), "0.0.0.0", PORT)
    print("ready", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
