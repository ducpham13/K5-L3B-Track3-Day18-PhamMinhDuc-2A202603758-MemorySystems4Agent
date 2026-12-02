from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def _get_session(self, thread_id: str) -> SessionState:
        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        return self.sessions[thread_id]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._get_session(thread_id)

        prompt_tokens = 0
        for m in session.messages:
            prompt_tokens += estimate_tokens(m['content'])
        prompt_tokens += estimate_tokens(message)

        session.messages.append({'role': 'user', 'content': message})

        response_text = self._generate_offline_response(session, message)

        session.messages.append({'role': 'assistant', 'content': response_text})

        msg_tokens = estimate_tokens(message)
        resp_tokens = estimate_tokens(response_text)
        session.token_usage += msg_tokens + resp_tokens
        session.prompt_tokens_processed += prompt_tokens + resp_tokens

        return {'response': response_text, 'mode': 'offline'}

    def _generate_offline_response(self, session: SessionState, message: str) -> str:
        low = message.lower()
        history_text = ' '.join(m['content'] for m in session.messages if m['role'] == 'user')
        history_low = history_text.lower()

        if 'tên' in low and ('gì' in low or 'là ai' in low or 'không' in low):
            import re
            m = re.search(r'tên\s+(?:là\s+|mình\s+là\s+)?([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9_\s]+)', history_text)
            if m:
                return f"Tên của bạn là {m.group(1).strip().rstrip('.')}."
            return "Mình không biết tên bạn."

        if 'ở đâu' in low or 'nơi ở' in low or 'sống ở' in low or 'đang ở' in low:
            from vi_text import find_known_locations
            locs = find_known_locations(history_text)
            if locs:
                return f"Bạn đang ở {locs[-1][0]}."
            return "Mình không biết bạn ở đâu."

        if 'nghề' in low or 'làm gì' in low or 'công việc' in low:
            import re
            m = re.search(r'(?:làm|là)\s+((?:backend|frontend|mlops|devops)\s*engineer)', history_low)
            if m:
                return f"Bạn đang làm {m.group(1)}."
            return "Mình không biết nghề của bạn."

        return f"Đã nhận: {message[:80]}"

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
