# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve Pollen's usage preference locally for the lifetime of a simulated duck."""
import asyncio
import json
from pathlib import Path
import sys


async def serve(socket_path):
    enabled = False

    async def handle(reader, writer):
        nonlocal enabled
        try:
            async for line in reader:
                request = json.loads(line)
                if request.get("id") is None:
                    continue
                reply = {"jsonrpc": "2.0", "id": request["id"]}
                method = request.get("method")
                if method == "hello":
                    # Pollen routes its version handshake to the updater too.
                    # configd runs the same release and returns its real build information.
                    config_reader, config_writer = await asyncio.open_unix_connection(
                        Path(socket_path).with_name("config.sock")
                    )
                    try:
                        config_writer.write(line)
                        await config_writer.drain()
                        writer.write(await asyncio.wait_for(config_reader.readline(), timeout=3))
                        await writer.drain()
                    finally:
                        config_writer.close()
                    continue
                if method == "telemetry.set":
                    params = request.get("params")
                    if isinstance(params, dict) and isinstance(params.get("enabled"), bool):
                        enabled = params["enabled"]
                    else:
                        reply["error"] = {"code": -32602, "message": "Expected boolean enabled"}
                elif method != "telemetry.status":
                    reply["error"] = {"code": -32601, "message": "Unsupported in simulation"}
                if "error" not in reply:
                    reply["result"] = {"enabled": enabled, "active": False}
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()

    async with await asyncio.start_unix_server(handle, socket_path) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1]))
