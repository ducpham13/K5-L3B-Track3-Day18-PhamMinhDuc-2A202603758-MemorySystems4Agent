from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, CompactMemoryManager, estimate_tokens


def norm(text):
    return unicodedata.normalize('NFC', text).casefold()


def make_config(tmp_path: Path):
    result = load_config(tmp_path)
    result.state_dir = tmp_path / 'state'
    result.state_dir.mkdir(parents=True, exist_ok=True)
    result.compact_threshold_tokens = 80
    result.compact_keep_messages = 2
    return result


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / 'profiles')

    assert store.read_text('alice') == ''

    store.write_text('alice', '- name: Alice\n- location: Hà Nội\n')
    assert 'Alice' in store.read_text('alice')
    assert 'Hà Nội' in store.read_text('alice')

    assert store.edit_text('alice', 'Hà Nội', 'Đà Nẵng') is True
    assert 'Đà Nẵng' in store.read_text('alice')
    assert 'Hà Nội' not in store.read_text('alice')

    assert store.edit_text('alice', 'không tồn tại xyz', 'abc') is False

    assert store.file_size('alice') > 0

    store.write_text('bob', '- name: Bob\n')
    assert 'Bob' in store.read_text('bob')
    assert 'Alice' not in store.read_text('bob')


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)

    for i in range(10):
        manager.append('thread_a', 'user', f'Đây là tin nhắn dài để kích hoạt compact lần {i}. ' * 20)

    ctx = manager.context('thread_a')
    assert manager.compaction_count('thread_a') > 0
    assert ctx['summary'].strip() != ''
    assert len(ctx['messages']) <= 4

    assert manager.compaction_count('thread_b') == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)

    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply('user1', 'thread1', 'Mình tên là Minh Đức. Mình đang sống ở Hà Nội.')
    result_b = baseline.reply('user1', 'thread2', 'Mình tên gì?')
    assert 'minh đức' not in norm(result_b['response'])

    adv = AdvancedAgent(cfg, force_offline=True)
    adv.reply('user1', 'thread1', 'Mình tên là Minh Đức. Mình đang sống ở Hà Nội.')

    adv2 = AdvancedAgent(cfg, force_offline=True)
    result_a = adv2.reply('user1', 'thread2', 'Mình tên gì và mình ở đâu?')
    answer = norm(result_a['response'])
    assert 'minh đức' in answer
    assert 'hà nội' in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)

    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for i in range(20):
        text = f'Nội dung kỹ thuật dài để kiểm tra compact hoạt động đúng. ' * 10 + str(i)
        baseline.reply('tester', 'long_thread', text)
        advanced.reply('tester', 'long_thread', text)

    assert advanced.compaction_count('long_thread') > 0
    assert advanced.prompt_token_usage('long_thread') < baseline.prompt_token_usage('long_thread')
