# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restricted Hermes runtime for the compact robot planner."""

import ipaddress
import os
import sys
import tempfile
from urllib.parse import urlsplit

from ..config import HERMES_ROOT as DEFAULT_HERMES_ROOT
from ..models import COMPACT_CONTEXT_TOKENS


def _restrict_network(base_url: str) -> None:
    """Fail closed on any non-Qwen socket destination, including background probes."""
    parsed = urlsplit(base_url)
    allowed_address = ipaddress.ip_address(parsed.hostname)
    allowed_port = parsed.port or 80

    def audit(event, args):
        if event == 'socket.connect':
            address = args[1]
            if not isinstance(address, tuple) or len(address) < 2:
                raise PermissionError('Only the local Qwen endpoint is allowed in this worker.')
            try:
                permitted = ipaddress.ip_address(address[0]) == allowed_address and address[1] == allowed_port
            except ValueError:
                permitted = False
            if not permitted:
                raise PermissionError('Network destination is outside the local Qwen endpoint.')
        elif event == 'socket.getaddrinfo':
            try:
                permitted = ipaddress.ip_address(args[0]) == allowed_address
            except (ValueError, TypeError):
                permitted = False
            if not permitted:
                raise PermissionError('External name lookup is disabled in this worker.')
    sys.addaudithook(audit)


class ToolOnlyAgentMixin:
    """App-local instrumentation and summary suppression; no global Hermes edits."""
    actual_api_calls = 0

    def _interruptible_api_call(self, *args, **kwargs):
        self.actual_api_calls += 1
        return super()._interruptible_api_call(*args, **kwargs)

    def _interruptible_streaming_api_call(self, *args, **kwargs):
        self.actual_api_calls += 1
        return super()._interruptible_streaming_api_call(*args, **kwargs)

    def _handle_max_iterations(self, messages, api_call_count):
        return 'Tool proposal phase ended; execution is owned by the application.'


class HermesRuntime:
    """Import Hermes once; keep its immutable worker policy and endpoint fixed.

    No AIAgent, conversation, recorder, or HTTP client is reused. The private
    bootstrap home lives until this process exits because some imported Hermes
    modules retain paths relative to it. Each request also gets a fresh home.
    """
    def __init__(self, request):
        self.identity = (request['base_url'], request['model'])
        self.requests = 0
        self.cache_prompt = os.environ.get('DUCK_PROMPT_CACHE', '0') == '1'
        self.root = DEFAULT_HERMES_ROOT.resolve()
        if not (self.root / 'run_agent.py').is_file():
            raise RuntimeError(f'Hermes installation was not found at {self.root}.')
        _restrict_network(request['base_url'])
        inherited = {k: v for k, v in os.environ.items() if k in {
            'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'SSL_CERT_FILE', 'SSL_CERT_DIR'}}
        os.environ.clear()
        os.environ.update(inherited)
        self.home = tempfile.TemporaryDirectory(prefix='duck-video-runtime-')
        os.environ['HERMES_HOME'] = self.home.name
        os.environ['HERMES_SINGLE_QUERY_SESSION'] = '1'
        sys.path.insert(0, str(self.root))
        from agent.safe_worker_policy import _bind_safe_worker_policy
        _bind_safe_worker_policy(safe_mode=True, ignore_user_config=True, config={
            'model': {'default': request['model'], 'provider': 'custom',
                      'base_url': request['base_url'], 'context_length': COMPACT_CONTEXT_TOKENS},
            'compression': {'enabled': False},
            'memory': {'memory_enabled': False, 'user_profile_enabled': False},
            'skills': {'auto_load': []}, 'tools': {'tool_search': {'enabled': 'off'}},
            'agent': {'max_iterations': 1, 'auto_recovery_cycles': 0},
        })
        os.environ['HERMES_DISABLE_LAZY_INSTALLS'] = '1'
        os.environ['HERMES_HOME'] = str(self.root.parent)
        import hermes_bootstrap  # noqa: F401
        os.environ['HERMES_HOME'] = self.home.name
        from run_agent import AIAgent
        import agent.agent_init as hermes_init
        from tools.registry import registry
        hermes_init.MINIMUM_CONTEXT_LENGTH = COMPACT_CONTEXT_TOKENS
        self.agent_class, self.registry = AIAgent, registry
