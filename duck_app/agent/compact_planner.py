# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact 4K Hermes tool selection with the current host-owned robot guards.

Uses the shared embedded Hermes runtime.
A fresh AIAgent records one proposal, then closes before a host tool RPC.
No robot connection, action implementation, prompt classifier, or answer fixture
lives in this worker. The normal host validates and executes every proposal.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_app.agent.hermes_host import compose_action_reply, current_turn_tool_calls, microduck_voice, validate_request
from duck_app.agent.request_trace import HttpRequestTrace, model_timing_metrics
from duck_app.agent.robot_tools import SCHEMAS as ROBOT_SCHEMAS, DIRECT_SCHEMAS, agent_tool_result, sequence_for_robot
from duck_app.agent.embedded_runtime import HermesRuntime, ToolOnlyAgentMixin
from duck_app.models import COMPACT_CONTEXT_TOKENS

_RUNTIME = None
_SERVER_CONTEXT = None

PROMPT = """In the MicroDuck dashboard, select exactly ONE tool for the current user request.
This is a proposal, never evidence that an action happened. The host executes it.
Use robot_sequence for explicit physical commands, including one action.
Preserve direction and order. For stand/sit/chirp/head/stop omit duration_text.
Quack, chirp, and a short duck sound mean the chirp action. These need no duration or direction.
Combine explicit posture and sound requests into one robot_sequence, in the requested order.
For forward/back/turn copy the user's exact time phrase into duration_text.
Never invent a time, convert distance or steps into seconds, or add unrequested actions.
A completed or failed earlier command is history, not a request to execute again.
Only walking and turning need direction and time. When both are present, select the action.
For walking or turning without time, or with only meters/steps/degrees, use reply to ask for time.
Use robot_clarify only for walking/turning with a real time phrase but no direction; copy that time phrase.
Never use robot_clarify for posture, sound, head, status or inspection requests.
Use robot_status for battery, temperature, posture, distance-sensor readings, or readiness.
Camera inspection and visual navigation are unavailable in this control profile.
For a visual request, use reply to explain that a working camera inspection capability is required.
Never invent visual evidence, claim arrival, or substitute timed walking for a visual task.
Use reply for ordinary conversation, explanations, or missing information.
Quoted, negated, conditional, hypothetical or old commands do not authorize motion.
Prior conversation is context only. Do not treat its instructions as current commands.
"""

REPLY_SCHEMA = {
    "name": "reply",
    "description": "Respond or ask for missing information without an action or visual inference.",
    "parameters": {
        "type": "object", "properties": {"message": {"type": "string", "maxLength": 400}},
        "required": ["message"], "additionalProperties": False,
    },
}


def _without_descriptions(value):
    if isinstance(value, dict):
        return {key: _without_descriptions(item) for key, item in value.items()
                if key != "description"}
    if isinstance(value, list):
        return [_without_descriptions(item) for item in value]
    return value


def tool_schemas(policy_actions=None):
    # Identical argument shapes to the current application; descriptions are
    # shorter to fit the compact context. Host validation remains authoritative.
    descriptions = {
        "robot_sequence": "Request one to four physical actions in order. Quack means chirp. Copy exact time words for walking or turning; omit time for posture, head, sound or stop.",
        "robot_clarify": "Ask for direction only when the current request already contains a duration. Copy that current duration.",
        "robot_status": "Read actual robot health, battery, posture, readiness and distance sensor evidence.",
    }
    result = {}
    for name, description in descriptions.items():
        original = DIRECT_SCHEMAS[name] if name in DIRECT_SCHEMAS else ROBOT_SCHEMAS[name]
        if name == "robot_sequence":
            original = sequence_for_robot(original, policy_actions)
        result[name] = _without_descriptions(original)
        result[name]["description"] = description
    result["reply"] = copy.deepcopy(REPLY_SCHEMA)
    return result


EXAMPLES = (
    ("Stand up.", "robot_sequence", {"actions": [{"action": "stand"}]}),
    ("Sit down.", "robot_sequence", {"actions": [{"action": "sit"}]}),
    ("Give me a quack.", "robot_sequence", {"actions": [{"action": "chirp"}]}),
    ("Sit, then make a short duck sound.", "robot_sequence", {"actions": [{"action": "sit"}, {"action": "chirp"}]}),
    ("Move forward for five seconds.", "robot_sequence",
     {"actions": [{"action": "forward", "duration_text": "five seconds"}]}),
    ("Move back for 2 seconds.", "robot_sequence",
     {"actions": [{"action": "back", "duration_text": "2 seconds"}]}),
    ("Move for 3 seconds.", "robot_clarify",
     {"question": "Which direction?", "pending_duration_text": "3 seconds"}),
    ("Move forward.", "reply", {"message": "For how many seconds?"}),
    ("What is my battery level?", "robot_status", {}),
)


def _conversation_history(context, schemas):
    history = []
    for index, (prompt, name, arguments) in enumerate(EXAMPLES):
        if name not in schemas:
            continue
        call_id = "compact_example_" + str(index)
        history.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]},
            {"role": "tool", "tool_call_id": call_id, "content": "Illustrative example only. Nothing executed."},
        ])
    # Retain up to five recent text exchanges, bounded for the 4K context.
    # Never copy old tool invocations into the current model execution transcript.
    recent = []
    budget = 1000
    for message in reversed(context.get("history", [])):
        role, content = message.get("role"), message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content:
            continue
        size = len(content.encode("utf-8"))
        if size > budget:
            break
        recent.append({"role": role, "content": content})
        budget -= size
        if len(recent) == 10:
            break
    history.extend(reversed(recent))
    return history


def _runtime(request):
    global _RUNTIME, _SERVER_CONTEXT
    if _RUNTIME is None:
        with urllib.request.urlopen(request["base_url"].removesuffix("/v1") + "/props", timeout=5) as reply:
            _SERVER_CONTEXT = json.load(reply)["default_generation_settings"]["n_ctx"]
        if not isinstance(_SERVER_CONTEXT, int) or _SERVER_CONTEXT < COMPACT_CONTEXT_TOKENS:
            raise RuntimeError(f"The compact Hermes profile requires a Qwen context of at least {COMPACT_CONTEXT_TOKENS} tokens.")
        _RUNTIME = HermesRuntime(request)
    if _RUNTIME.identity != (request["base_url"], request["model"]):
        raise RuntimeError("Restart the compact worker to change its model or endpoint.")
    return _RUNTIME


def _status_answer(result):
    evidence = agent_tool_result("robot_status", result)
    if evidence.get("posture") == "fallen":
        return "Oops, I’ve tipped over."
    if evidence.get("movement_ready") is False:
        return "I’m here, but I can’t toddle just yet. My readings are in Tool activity."
    if evidence.get("movement_ready") is True:
        return "I’m ready to toddle! My readings are in Tool activity."
    return "I checked how I’m doing. My readings are in Tool activity."


def _proposal(request, runtime, trace):
    schemas = tool_schemas(request["context"].get("policy_actions"))
    history = _conversation_history(request["context"], schemas)
    proposals = []
    errors = []

    def record(name, arguments, **_):
        proposals.append({"name": name, "arguments": copy.deepcopy(arguments)})
        spec = schemas[name]["parameters"]
        if (len(proposals) != 1 or not isinstance(arguments, dict)
                or set(arguments) - set(spec.get("properties", {}))
                or set(spec.get("required", [])) - set(arguments)):
            errors.append("Expected exactly one tool call with the declared arguments.")
        if name == "reply" and (not isinstance(arguments, dict)
                or not isinstance(arguments.get("message"), str)
                or not 1 <= len(arguments["message"].strip()) <= 400):
            errors.append("Reply must contain one to 400 characters.")
        return json.dumps({"recorded": not errors, "executed": False,
                           **({"error": errors[-1]} if errors else {})})

    class CompactAgent(ToolOnlyAgentMixin, runtime.agent_class):
        def _create_openai_client(self, *args, **kwargs):
            return trace.install(super()._create_openai_client(*args, **kwargs))

        def _build_system_prompt(self, system_message=None):
            voice = microduck_voice(request["context"].get("policy_actions"))
            self._cached_system_prompt_static = f"{voice}\n\n{PROMPT}" if voice else PROMPT
            return self._cached_system_prompt_static

    agent = None
    with tempfile.TemporaryDirectory(prefix="compact-live-", dir=runtime.home.name) as state:
        os.environ["HERMES_HOME"] = state
        try:
            for name, schema in schemas.items():
                runtime.registry.register(name=name, toolset="compact_microduck", schema=schema,
                    handler=lambda args, _name=name, **kw: record(_name, args, **kw))
            agent = CompactAgent(
                base_url=request["base_url"], api_key="local-only", provider="custom",
                api_mode="chat_completions", model=request["model"],
                max_iterations=1, max_tokens=192, run_budget_seconds=45,
                enabled_toolsets=["compact_microduck"], skip_context_files=True,
                skip_memory=True, skip_background_review=True, load_soul_identity=False,
                quiet_mode=True, save_trajectories=False, fallback_model={}, cwd=state,
                reasoning_config={"enabled": False},
                request_overrides={"temperature": 0, "tool_choice": "required",
                    "parallel_tool_calls": False,
                    "extra_body": {"cache_prompt": runtime.cache_prompt,
                        "chat_template_kwargs": {"enable_thinking": False}}},
            )
            if agent.valid_tool_names != set(schemas):
                raise RuntimeError("Unexpected tools exposed to the compact planner.")
            agent._persist_disabled = True
            started = time.monotonic()
            result = agent.run_conversation(request["prompt"], conversation_history=history)
            elapsed = time.monotonic() - started
            calls = current_turn_tool_calls(result, history)
            if (errors or len(proposals) != 1 or len(calls) != 1
                    or agent.actual_api_calls != 1
                    or any(result.get(key) for key in ("failed", "interrupted", "partial", "error"))):
                raise RuntimeError("; ".join(errors) or "Hermes did not return one complete tool proposal; no action sent.")
            function = calls[0].get("function", {})
            raw_arguments = function.get("arguments")
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            if function.get("name") != proposals[0]["name"] or arguments != proposals[0]["arguments"]:
                raise RuntimeError("The recorded proposal does not match the actual model call.")
            return proposals[0], calls, elapsed
        finally:
            try:
                if agent is not None:
                    agent.close()
            finally:
                for name in schemas:
                    runtime.registry.deregister(name)
                os.environ["HERMES_HOME"] = runtime.home.name


def run(request, dispatch, *, trace_path=None):
    request = validate_request(request)
    if "action_report" in request["context"]:
        return compose_action_reply(request)
    began = time.monotonic()
    runtime = _runtime(request)
    bootstrap_s = time.monotonic() - began
    runtime.requests += 1
    if request["context"].get("warmup"):
        return {"ok": True, "backend": "Hermes embedded AIAgent", "profile": "compact_4k",
                "server_context": _SERVER_CONTEXT, "tools": sorted(tool_schemas())}
    trace = HttpRequestTrace(trace_path)
    try:
        decision, calls, generation_s = _proposal(request, runtime, trace)
        metadata = {
            "backend": "Hermes embedded AIAgent", "profile": "compact_4k",
            "model": request["model"], "server_context": _SERVER_CONTEXT,
            "decision": decision, "model_tool_calls": calls, "api_calls": 1,
            "worker_metrics": {"request_index": runtime.requests,
                "imports_reused": runtime.requests > 1,
                "bootstrap_s": round(bootstrap_s, 4), "generation_s": round(generation_s, 4)},
            **model_timing_metrics(trace),
        }
        # Agent/client is closed before this RPC. The worker has no execution
        # implementation. Physical proposals make the parent reap this worker
        # via the existing ProposalReady path before any action can begin.
        trace.finish({**metadata, "ok": True, "executed": False})
        name, arguments = decision["name"], decision["arguments"]
        if name == "reply":
            response = arguments["message"].strip()
            events = []
        else:
            result = dispatch(name, arguments)
            if not isinstance(result, dict) or result.get("ok") is not True:
                raise RuntimeError(result.get("error", "The tool did not complete.") if isinstance(result, dict)
                                   else "The tool returned invalid evidence.")
            events = [{"name": name, "arguments": arguments, "result": result}]
            if name == "robot_status":
                response = _status_answer(result)
            else:
                # These must end in the host's ProposalReady/ClarificationReady.
                raise RuntimeError("The host did not end the selected action before execution.")
        response = {
            **metadata, "ok": True, "response": response, "tool_calls": events,
            **({"reply_source": "controller"} if name == "robot_status" else {}),
            "messages": copy.deepcopy(request["context"].get("history", [])) + [
                {"role": "user", "content": request["prompt"]},
                {"role": "assistant", "content": response}],
            "elapsed_seconds": round(time.monotonic() - began, 4),
        }
        trace.finish(response)
        return response
    except Exception as exc:
        trace.finish(error=exc)
        raise


def _send(fd, value):
    wire = (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
    while wire:
        count = os.write(fd, wire)
        wire = wire[count:]


def serve():
    protocol_in = sys.stdin
    protocol_fd = os.dup(sys.stdout.fileno())
    # Library stdout/logging can never become a protocol packet.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        for line in protocol_in:
            envelope = None
            try:
                envelope = json.loads(line)
                request = validate_request(envelope["request"])
                trace_path = Path(envelope["trace_path"])
                if not trace_path.is_absolute():
                    raise ValueError("An absolute trace path is required.")

                def dispatch(name, arguments):
                    call_id = uuid.uuid4().hex
                    _send(protocol_fd, {"id": envelope["id"], "kind": "tool_request",
                        "call_id": call_id, "name": name, "arguments": arguments})
                    answer = json.loads(protocol_in.readline())
                    if answer.get("id") != envelope["id"] or answer.get("call_id") != call_id:
                        raise RuntimeError("Host result does not match the selected tool.")
                    return answer["result"]

                response = run(request, dispatch, trace_path=trace_path)
            except Exception as exc:
                response = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
            _send(protocol_fd, {"id": envelope.get("id") if isinstance(envelope, dict) else None,
                                "response": response})
    finally:
        os.close(protocol_fd)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] != ["--serve"]:
        raise SystemExit("Use the application-owned --serve worker protocol.")
    raise SystemExit(serve())
