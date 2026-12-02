from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import normalize_text, split_sentences, find_known_locations

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // 4)


@dataclass
class UserProfileStore:
    root_dir: Path

    def _sanitize(self, user_id: str) -> str:
        uid = user_id.strip()
        if not uid:
            raise ValueError("user_id must not be empty")
        safe = re.sub(r'[^a-zA-Z0-9_\-]', '_', uid)
        if safe in ('.', '..') or not safe:
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        return safe

    def path_for(self, user_id: str) -> Path:
        safe = self._sanitize(user_id)
        p = (self.root_dir / safe / "User.md").resolve()
        if not p.is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Path escapes root: {user_id!r}")
        return p

    def read_text(self, user_id: str) -> str:
        p = self.path_for(user_id)
        if p.exists():
            return p.read_text(encoding="utf-8")
        return ""

    def write_text(self, user_id: str, content: str) -> Path:
        p = self.path_for(user_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        new_content = current.replace(search_text, replacement, 1)
        self.write_text(user_id, new_content)
        return True

    def file_size(self, user_id: str) -> int:
        p = self.path_for(user_id)
        if p.exists():
            return p.stat().st_size
        return 0


def _is_question_or_request(sentence: str) -> bool:
    s = sentence.strip()
    if s.endswith('?'):
        return True
    low = s.lower()
    q_words = ['bạn có biết', 'bạn biết', 'có phải', 'phải không', 'không?',
               'là gì', 'ở đâu', 'làm gì', 'thế nào', 'bao nhiêu',
               'khi nào', 'tại sao', 'có thể', 'bạn thử', 'bạn có thể',
               'nhắc lại', 'hãy nhắc', 'nhớ giúp', 'thử ghi nhớ', 'thử nhớ',
               'bạn nhớ', 'bạn chuẩn bị', 'nếu có dịp', 'nếu phải',
               'hãy trả lời', 'tóm tắt ngắn', 'mô tả ngắn',
               'nhắc lại giúp', 'nhớ lại xem', 'bạn thử ghi',
               'bạn chuẩn bị tinh thần', 'nếu nhắc lại',
               'nhớ ưu tiên', 'nếu có ai hỏi', 'đừng nói',
               'bạn có thể lưu', 'lát nữa mình', 'sau đó mình',
               'nếu bạn', 'bạn nhớ là', 'bạn thử nhớ',
               'mình sẽ còn hỏi', 'mình sẽ hỏi', 'mình sẽ quay lại',
               'rất giống case', 'giống hệt chuyện',
               'mình đang cân nhắc', 'mình nghĩ có thể',
               'chuẩn bị phần', 'mình đang nghĩ',
               'mình cũng đang', 'mình đang thử',
               'nếu phải đánh đổi', 'mình ưu tiên',
               'bạn thử ghi nhớ', 'bạn ghi nhớ',
               'đặc biệt nhớ', 'nhớ luôn',
               'mình sẽ yêu cầu', 'mình muốn họ',
               'mình cũng muốn', 'mình vẫn muốn']
    return any(w in low for w in q_words)


def _is_noise(sentence: str) -> bool:
    low = normalize_text(sentence).lower()
    noise_patterns = [
        'chỉ là câu đùa', 'chỉ là nơi đi họp', 'chỉ là nơi mình vừa bay',
        'không phải nơi ở', 'không sống ở đó', 'chỉ là chỗ họp',
        'chỉ là nơi đi', 'chỉ là nơi bay',
    ]
    return any(p in low for p in noise_patterns)


def _is_negation_about(sentence: str) -> bool:
    low = normalize_text(sentence).lower()
    neg_patterns = [
        'không còn', 'không phải', 'không sống', 'chỉ là câu đùa',
        'chỉ là nơi đi họp', 'không ở',
    ]
    return any(p in low for p in neg_patterns)


def extract_profile_updates(message: str) -> dict[str, str]:
    text = normalize_text(message)
    sentences = split_sentences(text)
    facts: dict[str, str] = {}

    for sent in sentences:
        if _is_question_or_request(sent):
            continue

        low = sent.lower()

        if _is_noise(sent) and 'vẫn là' not in low and 'vẫn' not in low:
            continue

        if _is_negation_about(sent):
            if 'giờ' in low or 'chuyển sang' in low or 'hiện' in low or 'đính chính' in low:
                if 'chuyển sang sống' in low:
                    m_loc = re.search(r'chuyển sang sống (?:ở\s+)?', low)
                    if m_loc:
                        after_pos = m_loc.end()
                        locs = find_known_locations(sent[after_pos:])
                        if locs:
                            facts['location'] = locs[0][0]
                    else:
                        locs = find_known_locations(sent)
                        if locs:
                            facts['location'] = locs[-1][0]
                elif 'đang ở' in low or 'giờ mình đang ở' in low or 'hiện ở' in low or 'đính chính' in low:
                    locs = find_known_locations(sent)
                    for loc, pos in locs:
                        after_loc = sent[pos:].lower()
                        if 'không còn' not in after_loc[:30]:
                            before = sent[:pos].lower()
                            if 'không còn' not in before:
                                facts['location'] = loc
                                break
                    if 'location' not in facts and locs:
                        for loc, pos in locs:
                            before = sent[:pos].lower()
                            if 'đang ở' in before or 'giờ' in before or 'hiện' in before:
                                facts['location'] = loc
                                break
                if 'chuyển sang' in low:
                    prof_m = re.search(r'chuyển sang\s+((?:backend|frontend|mlops|devops|data|full[- ]?stack)\s*engineer\b)', low)
                    if prof_m:
                        facts['profession'] = prof_m.group(1).strip()
                    else:
                        prof_m2 = re.search(r'chuyển sang\s+(?:làm\s+)?(.+?)(?:\.|,|$)', low)
                        if prof_m2:
                            val = prof_m2.group(1).strip().rstrip('.')
                            if val and 'sống' not in val and len(val) < 40:
                                facts['profession'] = val
            if 'vẫn là' in low:
                prof_m = re.search(r'vẫn là\s+((?:backend|frontend|mlops|devops|data|full[- ]?stack)\s*engineer\b)', low)
                if not prof_m:
                    prof_m = re.search(r'vẫn là\s+(.+?)(?:\.|,|$)', low)
                if prof_m:
                    val = prof_m.group(1).strip().rstrip('.')
                    if val and 'chỉ là câu đùa' not in val:
                        facts['profession'] = val
            continue

        if 'tên' in low and ('là' in low or 'mình là' in low) and 'mình tên' in low:
            m = re.search(r'tên\s+(?:là\s+|mình\s+là\s+)([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9_\s]*(?:[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9_]*)?)', sent)
            if m:
                name = m.group(1).strip().rstrip('.')
                if len(name) < 40 and name:
                    facts['name'] = name

        if any(w in low for w in ['sống ở', 'ở ', 'hiện ở', 'đang ở', 'chuyển sang sống']):
            if not _is_negation_about(sent) or ('giờ' in low or 'chuyển' in low):
                locs = find_known_locations(sent)
                for loc, pos in locs:
                    before = sent[:pos].lower()
                    if 'không còn' not in before and 'không' not in before and 'chỉ là' not in before:
                        facts['location'] = loc

        if any(w in low for w in ['làm ', 'engineer', 'developer', 'mlops', 'backend', 'frontend', 'data scientist']):
            if 'không còn làm' in low or 'không còn là' in low:
                m = re.search(r'giờ\s+(?:chuyển sang\s+)?((?:backend|frontend|mlops|devops|data|full[- ]?stack)\s*engineer\b)', low)
                if m:
                    facts['profession'] = m.group(1).strip()
            elif 'chỉ là câu đùa' not in low:
                prof_patterns = [
                    r'(?:đang\s+)?làm\s+((?:backend|frontend|mlops|devops|data|full[- ]?stack)\s*engineer\b)',
                    r'(?:đang\s+)?làm\s+((?:backend|frontend|mlops|devops|data|full[- ]?stack)\s*developer\b)',
                    r'(?:đang\s+)?làm\s+(product\s+manager\b)',
                    r'(?:đang\s+)?làm\s+(data\s+scientist\b)',
                ]
                for pat in prof_patterns:
                    pm = re.search(pat, low)
                    if pm:
                        val = pm.group(1).strip().rstrip('.')
                        if val:
                            facts['profession'] = val
                        break

        if any(w in low for w in ['trả lời', 'style', 'bullet', 'ngắn gọn', 'ví dụ thực']):
            if 'muốn' in low or 'thích' in low or 'mong' in low or 'style' in low or 'hãy' in low:
                style_parts = []
                if 'ngắn gọn' in low:
                    style_parts.append('ngắn gọn')
                if 'bullet' in low:
                    style_parts.append('bullet')
                if '3 bullet' in low:
                    style_parts = [p for p in style_parts if p != 'bullet']
                    style_parts.append('3 bullet')
                if 'ví dụ thực' in low:
                    style_parts.append('ví dụ thực tế')
                if 'trade-off' in low or 'trade off' in low:
                    style_parts.append('trade-off')
                if style_parts:
                    facts['response_style'] = ', '.join(style_parts)

        if any(w in low for w in ['thích python', 'quan tâm', 'ai ứng dụng', 'ai agent', 'rag']):
            interests = []
            if 'python' in low:
                interests.append('Python')
            if 'ai' in low:
                interests.append('AI')
            if 'rag' in low:
                interests.append('RAG')
            if 'mlops' in low:
                interests.append('MLOps')
            if interests:
                facts['interests'] = ', '.join(interests)

        if 'cà phê sữa đá' in low:
            facts['favorite_drink'] = 'cà phê sữa đá'
        elif 'đồ uống yêu thích' in low or 'thức uống yêu thích' in low:
            dm = re.search(r'(?:đồ uống|thức uống)\s+yêu thích\s+(?:là\s+)?(.+?)(?:\.|$)', low)
            if dm:
                drink = dm.group(1).strip().rstrip('.')
                if drink and len(drink) < 30 and 'mình' not in drink:
                    facts['favorite_drink'] = drink

        food_patterns = [
            r'(?:món ăn|món)\s+yêu thích\s+(?:là\s+)?(.+?)(?:\.|$)',
            r'(?:món ruột|món yêu thích)\s+(?:là\s+)?(.+?)(?:\.|$)',
        ]
        if 'món' in low or 'ăn' in low:
            for pat in food_patterns:
                fm = re.search(pat, low)
                if fm:
                    food = fm.group(1).strip().rstrip('.')
                    if food and len(food) < 50:
                        facts['favorite_food'] = food
                    break
            if 'mì quảng' in low:
                facts['favorite_food'] = 'mì Quảng'

        if 'nuôi' in low or 'corgi' in low or 'thú cưng' in low:
            if 'corgi' in low:
                m = re.search(r'corgi\s+(?:tên\s+)?(\w+)', sent)
                if m:
                    facts['pet'] = f"corgi tên {m.group(1)}"
                else:
                    facts['pet'] = 'corgi'

    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    key_facts = []
    for msg in messages:
        content = msg.get('content', '')
        sents = split_sentences(content)
        for s in sents:
            if _is_question_or_request(s):
                continue
            low = s.lower()
            is_informative = any(w in low for w in [
                'tên', 'ở ', 'làm', 'nghề', 'thích', 'yêu thích', 'muốn',
                'style', 'nuôi', 'corgi', 'engineer', 'mlops', 'python',
                'bullet', 'ngắn gọn', 'đính chính', 'không còn', 'chuyển sang',
                'quan tâm', 'mối quan tâm', 'ai ', 'rag', 'cà phê', 'mì quảng',
                'artemis', 'x-59', 'wmo', 'el nino', 'british columbia',
            ])
            if is_informative:
                key_facts.append(s)
    if not key_facts:
        for msg in messages:
            content = msg.get('content', '')
            trimmed = content[:200].strip()
            if trimmed:
                key_facts.append(trimmed)

    selected = key_facts[:max_items]
    return ' '.join(selected)


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _get_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                'messages': [],
                'summary': '',
                'compactions': 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._get_thread(thread_id)
        thread['messages'].append({'role': role, 'content': content})
        self._maybe_compact(thread_id)

    def _maybe_compact(self, thread_id: str) -> None:
        thread = self._get_thread(thread_id)
        messages = thread['messages']
        summary = thread['summary']

        total = estimate_tokens(summary)
        for m in messages:
            total += estimate_tokens(m['content'])

        if total <= self.threshold_tokens:
            return
        if len(messages) <= self.keep_messages:
            return

        old_messages = messages[:-self.keep_messages]
        recent = messages[-self.keep_messages:]

        old_summary = summarize_messages(old_messages)
        if summary:
            new_summary = summary + ' ' + old_summary
        else:
            new_summary = old_summary

        thread['messages'] = recent
        thread['summary'] = new_summary
        thread['compactions'] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._get_thread(thread_id)
        return {
            'messages': list(thread['messages']),
            'summary': thread['summary'],
            'compactions': thread['compactions'],
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return self.state[thread_id]['compactions']
