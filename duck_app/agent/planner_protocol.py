# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned control-flow messages between the controller and Hermes worker."""
import json
import threading
import uuid


class PlannerHandoff(Exception):
    """A controller selection that must end the current agent before execution.

    Only controller code raises this marker. It is not inferred from a tool's
    result, an error string, or model output.
    """


class OwnedTurnEnded(BaseException):
    """Unwind the worker after an end-turn message on the parent-owned pipe.

    This must not become a recoverable tool error inside Hermes. It is caught
    only by our outer worker loop, after the fresh agent's cleanup has run.
    """

    def __init__(self, call_id):
        super().__init__('The controller ended this owned tool-selection turn')
        self.call_id = call_id


class OwnedToolChannel:
    """Serialize callbacks on one request's pipe and fence off retired callbacks.

    Hermes may run tools on worker threads. Neither an overlapping callback nor
    a late callback from a retired agent may consume the next request's input.
    """

    def __init__(self, protocol_in, protocol_out, envelope_id):
        self.protocol_in, self.protocol_out = protocol_in, protocol_out
        self.envelope_id = envelope_id
        self.handoff_call_id = None
        self._closed = False
        self._lock = threading.Lock()

    def __call__(self, name, args):
        with self._lock:
            if self.handoff_call_id is not None:
                raise OwnedTurnEnded(self.handoff_call_id)
            if self._closed:
                raise RuntimeError('The Hermes tool channel is closed; no call sent')
            call_id = uuid.uuid4().hex
            self.protocol_out.write(json.dumps({'id': self.envelope_id, 'kind': 'tool_request',
                'call_id': call_id, 'name': name, 'arguments': args}) + '\n')
            self.protocol_out.flush()
            answer = json.loads(self.protocol_in.readline())
            if (not isinstance(answer, dict) or answer.get('id') != self.envelope_id
                    or answer.get('call_id') != call_id):
                raise RuntimeError('Tool result does not match the active Hermes call')
            if answer.get('kind') == 'end_turn':
                if set(answer) != {'id', 'call_id', 'kind'}:
                    raise RuntimeError('Invalid owned turn-ending message')
                self.handoff_call_id = call_id
                self._closed = True
                raise OwnedTurnEnded(call_id)
            return answer['result']

    def close(self):
        with self._lock:
            self._closed = True
