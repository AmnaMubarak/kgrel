"""Diagnostic: check whether the Phase 4 paraphrase_subset sentences are
already represented in the Phase 3 core.jsonl outputs.

If the overlap is 100%, scripts/14_paraphrase.py can reuse the original-
sentence triples from core.jsonl (one triple set per model per sentence)
and only needs to make the (50 x k paraphrases x M models) extraction
calls on the paraphrase variants, saving (50 x M) = 150 API calls.

Usage:
    python _check_overlap.py

This is a one-off sanity check kept at repo root so it's easy to re-run
if the paraphrase_subset.jsonl file is ever regenerated.
"""
import json

para_ids = set()
with open('data/sample/paraphrase_subset.jsonl', encoding='utf-8') as fh:
    for line in fh:
        if line.strip():
            para_ids.add(json.loads(line)['sent_id'])

for model in ['gpt-oss-120b', 'qwen3-27b', 'gpt-oss-20b']:
    core_ids = set()
    try:
        with open(f'data/runs/{model}/core.jsonl', encoding='utf-8') as fh:
            for line in fh:
                if line.strip():
                    core_ids.add(json.loads(line)['sent_id'])
    except FileNotFoundError:
        print(f'  {model:14s}  NO core.jsonl')
        continue
    overlap = para_ids & core_ids
    print(f'  {model:14s}  paraphrase sent_ids in core.jsonl: {len(overlap)}/{len(para_ids)}')

print(f'\n>>> paraphrase subset total = {len(para_ids)}')
print(f'>>> Reusing core.jsonl for originals saves {len(para_ids) * 3} API calls.')
