# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read Pollen's WebRTC frame timestamp and pixels from the same decoded GstBuffer."""
import asyncio
import os
from pathlib import Path
import struct
import sys
import threading

# Private receiver pipe. RGB rows can have up to three bytes of alignment padding.
HEADER = struct.Struct('!QIII')


class NativeCamera:
    def __init__(self, host, port, image=None):
        self.url = f'ws://{host}:{port}'
        self.image = image
        self.lock = asyncio.Lock()
        self.process = self.peer = None

    async def close(self):
        process, self.process = self.process, None
        self.peer = None
        if process is not None:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 2)
            except TimeoutError:
                process.kill()
                await process.wait()

    async def read(self, peer):
        async with self.lock:
            if self.peer != peer or self.process is None or self.process.returncode is not None:
                await self.close()
                script = str(Path(__file__).resolve())
                command = ['/usr/bin/python3', script]
                if self.image:
                    command = ['docker', 'run', '--rm', '-i', '--network', 'host', '--read-only',
                               '--tmpfs', '/tmp', '-e', 'HOME=/tmp', '--cap-drop', 'ALL',
                               '--user', f'{os.getuid()}:{os.getgid()}', '-v', f'{script}:/receiver.py:ro',
                               '--entrypoint', 'python3', self.image, '/receiver.py']
                self.process = await asyncio.create_subprocess_exec(
                    *command, self.url, peer, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
                self.peer = peer
            try:
                self.process.stdin.write(b'\n')
                await self.process.stdin.drain()
                stamp, width, height, stride = HEADER.unpack(await self.process.stdout.readexactly(HEADER.size))
                if not stamp:
                    return None
                if not (0 < width <= 4096 and 0 < height <= 4096 and width*3 <= stride <= width*3+3):
                    raise ValueError('Invalid native video dimensions')
                return stamp, width, height, stride, await self.process.stdout.readexactly(stride*height)
            except BaseException:
                await self.close()
                raise


def receive(url, peer):
    import gi
    gi.require_version('Gst', '1.0')
    gi.require_version('GstVideo', '1.0')
    from gi.repository import GLib, Gst, GstVideo

    Gst.init(None)
    pipeline = Gst.Pipeline.new('native-camera')
    source = Gst.ElementFactory.make('webrtcsrc')
    if source is None:
        raise RuntimeError('GStreamer webrtcsrc is required for camera observations')
    pipeline.add(source)
    sink = Gst.ElementFactory.make('appsink')
    sink.set_property('sync', False)
    sink.set_property('async', False)
    sink.set_property('max-buffers', 1)
    sink.set_property('drop', True)

    def link_video(_source, pad):
        if not pad.get_name().startswith('video') or sink.get_parent() is not None:
            return
        decoder = Gst.ElementFactory.make('decodebin')
        pipeline.add(decoder)
        pipeline.add(sink)
        decoder.connect('pad-added', lambda _, decoded: decoded.link(sink.get_static_pad('sink')))
        pad.link(decoder.get_static_pad('sink'))
        decoder.sync_state_with_parent()
        sink.sync_state_with_parent()

    def configure(_signaller, _peer, connection):
        # Pollen's check-frame-dating.py: preserve RFC 6051 reference timestamps through the jitterbuffer.
        connection.get_by_name('rtpbin').set_property('add-reference-timestamp-meta', True)

        def transceiver_added(_connection, transceiver):
            def disable_fec(*_):
                if int(transceiver.get_property('fec-type')):
                    transceiver.set_property('fec-type', 0)
            disable_fec()
            transceiver.connect('notify::fec-type', disable_fec)

        connection.connect('on-new-transceiver', transceiver_added)

    signaller = source.get_property('signaller')
    signaller.set_property('producer-peer-id', peer)
    signaller.set_property('uri', url)
    signaller.connect('webrtcbin-ready', configure)
    source.connect('pad-added', link_video)
    loop = GLib.MainLoop()
    threading.Thread(target=loop.run, daemon=True).start()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        for _ in sys.stdin.buffer:
            error = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if error:
                raise RuntimeError(error.parse_error()[0].message if error.type == Gst.MessageType.ERROR else 'Video ended')
            sample = sink.emit('try-pull-sample', Gst.SECOND // 2)
            buffer = sample.get_buffer() if sample else None
            meta = buffer.get_reference_timestamp_meta(None) if buffer else None
            if meta is None:
                sys.stdout.buffer.write(HEADER.pack(0, 0, 0, 0))
            else:
                sample = GstVideo.video_convert_sample(sample, Gst.Caps.from_string('video/x-raw,format=RGB'), Gst.SECOND)
                buffer = sample.get_buffer()
                info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
                stride = info.stride[0]
                sys.stdout.buffer.write(HEADER.pack(meta.timestamp, info.width, info.height, stride))
                sys.stdout.buffer.write(buffer.extract_dup(info.offset[0], stride*info.height))
            sys.stdout.buffer.flush()
    finally:
        pipeline.set_state(Gst.State.NULL)
        loop.quit()


if __name__ == '__main__':
    receive(*sys.argv[1:])
