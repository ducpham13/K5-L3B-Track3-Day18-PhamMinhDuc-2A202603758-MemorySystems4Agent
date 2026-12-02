from __future__ import annotations

import json
import tempfile
import unicodedata
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    norm_answer = unicodedata.normalize('NFC', answer).casefold()
    hits = sum(1 for e in expected if unicodedata.normalize('NFC', e).casefold() in norm_answer)
    if hits == len(expected):
        return 1.0
    elif hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    if not answer.strip():
        return 0.0
    recall = recall_points(answer, expected)
    score = recall * 3.0
    if len(answer) > 10:
        score += 0.5
    if len(answer) < 500:
        score += 0.5
    norm_a = unicodedata.normalize('NFC', answer).casefold()
    if expected:
        matched = sum(1 for e in expected if unicodedata.normalize('NFC', e).casefold() in norm_a)
        score += min(1.0, matched / max(len(expected), 1))
    return min(5.0, max(0.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    all_training_threads = []
    all_recall_threads = []
    all_users = set()
    recall_scores = []
    quality_scores = []

    users_before: dict[str, int] = {}
    for conv in conversations:
        uid = conv['user_id']
        all_users.add(uid)
        if uid not in users_before:
            users_before[uid] = agent.memory_file_size(uid)

    for conv in conversations:
        user_id = conv['user_id']
        training_thread = f"train_{conv['id']}_{uuid.uuid4().hex[:8]}"
        all_training_threads.append(training_thread)

        for turn in conv['turns']:
            agent.reply(user_id, training_thread, turn)

        for rq in conv.get('recall_questions', []):
            recall_thread = f"recall_{conv['id']}_{uuid.uuid4().hex[:8]}"
            all_recall_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, rq['question'])
            answer = result['response']
            expected = rq['expected_contains']
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_compactions = 0
    for tid in all_training_threads + all_recall_threads:
        total_agent_tokens += agent.token_usage(tid)
        total_prompt_tokens += agent.prompt_token_usage(tid)
        total_compactions += agent.compaction_count(tid)

    users_after: dict[str, int] = {}
    for uid in all_users:
        users_after[uid] = agent.memory_file_size(uid)

    memory_growth = sum(users_after.get(u, 0) - users_before.get(u, 0) for u in all_users)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        'Agent', 'Agent tokens only', 'Prompt tokens processed',
        'Cross-session recall', 'Response quality',
        'Memory growth (bytes)', 'Compactions',
    ]
    lines = ['| ' + ' | '.join(headers) + ' |']
    lines.append('|' + '|'.join(['---'] * len(headers)) + '|')
    for r in rows:
        vals = [
            r.agent_name,
            str(r.agent_tokens_only),
            str(r.prompt_tokens_processed),
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.2f}",
            str(r.memory_growth_bytes),
            str(r.compactions),
        ]
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])

    standard_path = config.data_dir / 'conversations.json'
    stress_path = config.data_dir / 'advanced_long_context.json'
    standard_convs = load_conversations(standard_path)
    stress_convs = load_conversations(stress_path)

    for suite_name, conversations in [('Standard', standard_convs), ('Long-Context Stress', stress_convs)]:
        rows = []
        for agent_name, AgentClass in [('Baseline', BaselineAgent), ('Advanced', AdvancedAgent)]:
            with tempfile.TemporaryDirectory() as tmpdir:
                suite_config = replace(config, state_dir=Path(tmpdir))
                suite_config.state_dir.mkdir(parents=True, exist_ok=True)
                agent = AgentClass(suite_config, force_offline=True)
                row = run_agent_benchmark(agent_name, agent, conversations, suite_config)
                rows.append(row)
        print(f"\n=== {suite_name} Benchmark ===")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
