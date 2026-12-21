# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard access to the simulator's loopback spectator camera."""

import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit
from urllib.request import Request, urlopen


class SceneView:
    VIEWS = ('perspective', 'top', 'front', 'side')

    def __init__(self, launch_file):
        self.launch_file = Path(launch_file)

    def info(self):
        url = json.loads(self.launch_file.read_text())['url']
        parsed = urlsplit(url)
        if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}
                or not parsed.port or parsed.username or parsed.password
                or not parse_qs(parsed.query).get('token')):
            raise ValueError('The Isaac viewer must use a local HTTP launch URL')
        return {'url': url, 'views': list(self.VIEWS)}

    def _request(self, path, payload=None):
        parsed = urlsplit(self.info()['url'])
        port = os.environ.get('DUCK_SIM_VIEWER_RELAY_PORT')
        netloc = f'127.0.0.1:{int(port)}' if port else parsed.netloc
        url = urlunsplit((parsed.scheme, netloc, path, parsed.query, ''))
        request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=5) as response:
            return response.read(), response.headers.get_content_type()

    def frame(self):
        return self._request('/frame.jpg')

    def select(self, payload):
        if not isinstance(payload, dict) or set(payload) != {'view'} or payload['view'] not in self.VIEWS:
            raise ValueError('Choose perspective, top, front or side')
        data, _ = self._request('/camera', payload)
        return json.loads(data)
