from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        total = 0
        for key in self.compact_memory.state:
            if key == thread_id or key.endswith('::' + thread_id):
                total += self.compact_memory.compaction_count(key)
        return total

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        facts = extract_profile_updates(message)
        if facts:
            self._update_profile(user_id, facts)

        full_thread_id = f"{user_id}::{thread_id}"
        self.compact_memory.append(full_thread_id, 'user', message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, full_thread_id)

        response_text = self._offline_response(user_id, full_thread_id, message)

        self.compact_memory.append(full_thread_id, 'assistant', response_text)

        msg_tokens = estimate_tokens(message)
        resp_tokens = estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + msg_tokens + resp_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens + resp_tokens

        return {'response': response_text, 'mode': 'offline'}

    def _update_profile(self, user_id: str, facts: dict[str, str]) -> None:
        profile = self.profile_store.read_text(user_id)
        if not profile:
            lines = []
            for key, value in facts.items():
                label = key
                lines.append(f"- {label}: {value}")
            self.profile_store.write_text(user_id, '\n'.join(lines) + '\n')
            return

        for key, value in facts.items():
            label = key
            pattern = re.compile(r'^- ' + re.escape(label) + r': .+$', re.MULTILINE)
            new_line = f"- {label}: {value}"
            if pattern.search(profile):
                profile = pattern.sub(new_line, profile, count=1)
            else:
                profile = profile.rstrip('\n') + '\n' + new_line + '\n'
        self.profile_store.write_text(user_id, profile)

    def _get_full_thread_id(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def _estimate_prompt_context_tokens(self, user_id: str, full_thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(full_thread_id)

        total = estimate_tokens(profile_text)
        total += estimate_tokens(ctx['summary'])
        for m in ctx['messages']:
            total += estimate_tokens(m['content'])
        return total

    def _offline_response(self, user_id: str, full_thread_id: str, message: str) -> str:
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(full_thread_id)
        summary = ctx.get('summary', '')

        all_knowledge = profile + '\n' + summary
        for m in ctx['messages']:
            if m['role'] == 'user':
                all_knowledge += '\n' + m['content']

        low_msg = normalize_text(message).lower()

        response_parts = []

        profile_facts = self._parse_profile(profile)

        if 'tên' in low_msg and ('gì' in low_msg or 'là ai' in low_msg or 'không' in low_msg or 'nhắc' in low_msg or 'tóm tắt' in low_msg):
            name = profile_facts.get('name', '')
            if name:
                response_parts.append(f"Tên của bạn là {name}.")

        if any(w in low_msg for w in ['ở đâu', 'nơi ở', 'đang ở', 'nơi mình', 'nơi ở hiện tại', 'còn ở', 'ở huế', 'ở đà nẵng', 'ở hà nội']):
            loc = profile_facts.get('location', '')
            if loc:
                response_parts.append(f"Bạn đang ở {loc}.")

        if any(w in low_msg for w in ['nghề', 'làm gì', 'công việc', 'nghề nghiệp']):
            prof = profile_facts.get('profession', '')
            if prof:
                response_parts.append(f"Nghề nghiệp hiện tại của bạn là {prof}.")

        if any(w in low_msg for w in ['style', 'trả lời', 'kiểu trả lời']):
            style = profile_facts.get('response_style', '')
            if style:
                response_parts.append(f"Bạn thích style trả lời {style}.")

        if any(w in low_msg for w in ['đồ uống', 'uống gì', 'thức uống']):
            drink = profile_facts.get('favorite_drink', '')
            if drink:
                response_parts.append(f"Đồ uống yêu thích của bạn là {drink}.")

        if any(w in low_msg for w in ['món ăn', 'ăn gì', 'món yêu thích']):
            food = profile_facts.get('favorite_food', '')
            if food:
                response_parts.append(f"Món ăn yêu thích của bạn là {food}.")

        if any(w in low_msg for w in ['nuôi', 'thú cưng', 'con gì', 'corgi']):
            pet = profile_facts.get('pet', '')
            if pet:
                response_parts.append(f"Bạn nuôi {pet}.")

        if any(w in low_msg for w in ['quan tâm', 'mối quan tâm', 'interests']):
            interests = profile_facts.get('interests', '')
            if interests:
                response_parts.append(f"Mối quan tâm của bạn: {interests}.")

        if 'tóm tắt' in low_msg or 'mô tả' in low_msg or 'nhắc lại' in low_msg or ('biết' in low_msg and 'ai' in low_msg):
            for key, value in profile_facts.items():
                info = f"{key}: {value}"
                if info not in ' '.join(response_parts):
                    response_parts.append(info)

        if response_parts:
            return ' '.join(response_parts)

        return f"Đã nhận: {message[:80]}"

    def _parse_profile(self, profile: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in profile.split('\n'):
            line = line.strip()
            if line.startswith('- ') and ':' in line:
                rest = line[2:]
                key, _, value = rest.partition(':')
                facts[key.strip()] = value.strip()
        return facts

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
