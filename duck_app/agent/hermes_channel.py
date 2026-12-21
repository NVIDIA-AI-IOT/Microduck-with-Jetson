# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-process RPC binding for the Hermes plugin; no direct robot credentials."""
import json

_handler = None


def bind(handler):
    global _handler
    _handler = handler


def invoke(name, args):
    if _handler is None:
        return json.dumps({'ok': False, 'error': 'MicroDuck dashboard transport is not connected'})
    return json.dumps(_handler(name, args), ensure_ascii=False)
