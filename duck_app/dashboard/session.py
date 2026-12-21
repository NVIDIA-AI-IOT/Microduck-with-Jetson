# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable Hermes messages, bounded at whole user-turn boundaries."""
import copy
import json
import uuid


def _conversation_messages(messages):
    """Retain exchanged evidence, excluding old model analysis and app guidance."""
    messages = copy.deepcopy(messages)
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        for key in ('reasoning', 'reasoning_content', 'reasoning_details'):
            message.pop(key, None)
        content = message.get('content')
        if not isinstance(content, str):
            continue
        # Migrate our previous hidden history suffixes without rewriting the
        # visible reply or losing the actual failure/execution outcome.
        for suffix in (' This request is finished; do not repeat it without a new request.',
                       ' Do not retry automatically; a new action request is required.'):
            if content.endswith(suffix):
                content = content[:-len(suffix)]
        if content == ('Application restarted. Previous unfinished actions are cancelled; '
                       'ask for a new action explicitly before moving.'):
            content = 'Application restarted. Previous unfinished actions are cancelled.'
        message['content'] = content
    return messages


class Conversation:
    def __init__(self, path, max_turns):
        self.path = path
        self.max_turns = max_turns
        self.session_id = uuid.uuid4().hex
        self.chat_id = None
        self.messages = []
        self.control = None
        self.notice = None
        try:
            saved = json.loads(self.path.read_text(encoding='utf-8'))
            history = saved['history']
            if not isinstance(history, list) or any(
                    not isinstance(m, dict) or m.get('role') not in {'user', 'assistant', 'tool'}
                    for m in history):
                raise ValueError('Invalid saved conversation')
            self.chat_id = saved.get('chat_id')
        except (OSError, ValueError, KeyError, TypeError):
            history = []
        self.update(history)
        if history:
            # Restore context, never execution authority or unfinished intent.
            self.cancel('Application restarted. Previous unfinished actions are cancelled.')

    def context(self):
        history = _conversation_messages(self.messages)
        if self.notice:
            history.append({'role': 'assistant', 'content': self.notice})
        return {'session_id': self.session_id, 'history': history}

    def update(self, messages):
        messages = _conversation_messages(messages)
        starts = [i for i, m in enumerate(messages) if m.get('role') == 'user']
        if len(starts) > self.max_turns:
            messages = messages[starts[-self.max_turns]:]
        self.messages = messages
        self.notice = None
        self.save()

    def append_turn(self, prompt, response):
        self.update(self.context()['history'] + [
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': response}])

    def control_context(self, control):
        if self.control is not None and control != self.control:
            self.cancel('Control ownership changed. Previous unfinished actions are cancelled.')
        self.control = copy.deepcopy(control)

    def cancel(self, reason):
        self.session_id = uuid.uuid4().hex
        # Coalesce repeated Stop/reconnect notices without dropping exchanges.
        self.notice = reason
        self.save()

    def reset(self):
        """Start an empty chat while retaining the previous context for audit."""
        archive = self.path.parent / 'chat-history'
        archive.mkdir(exist_ok=True)
        (archive / (uuid.uuid4().hex + '.json')).write_bytes(self.path.read_bytes())
        session_id = uuid.uuid4().hex
        chat_id = uuid.uuid4().hex
        self._write({'session_id': session_id, 'chat_id': chat_id,
                     'history': [], 'notice': None})
        self.session_id = session_id
        self.chat_id = chat_id
        self.messages = []
        self.notice = None
        self.control = None

    def save(self):
        self._write({'session_id': self.session_id, 'chat_id': self.chat_id,
                     'history': self.messages, 'notice': self.notice})

    def _write(self, saved):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False), encoding='utf-8')
        temporary.replace(self.path)
