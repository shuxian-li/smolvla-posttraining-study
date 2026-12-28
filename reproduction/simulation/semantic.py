"""Collect actual G2 actions for semantic review and pair labels with simulation goals."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from reproduction.assets import read, sha256, write
from .bank import load_bank, require
from .evaluate import actual_marker


def collect(run):
    completion = read(run / 'G2' / 'completion.json')
    require(completion['status'] == 'passed' and completion['independent_CPU_audits_passed'], 'Complete G2 and its audit first')
    bank = load_bank()
    require(completion['input_sha256'] == bank['input_sha256'], 'Incorrect simulation bank')
    examples, conditions = {}, []
    for condition in bank['conditions']:
        marker, folder = actual_marker(run, 'G2', 'TRIM_INTERFACE', condition)
        route = read(folder / 'route.json')
        instruction = bank['instructions'][condition['instruction_id']]
        require(route['original'] == instruction['original'], 'Wrong source instruction')
        identifier = None
        if route['status'] == 'execute':
            identity = [condition['instruction_id'], route['action_input']]
            identifier = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
            examples.setdefault(identifier, {'original': route['original'], 'actual_action_text': route['action_input'],
                                             'english_reference': instruction['english_gold'], 'conditions': []})
            examples[identifier]['conditions'].append(condition['condition_id'])
        conditions.append({'condition_id': condition['condition_id'], 'review_id': identifier, 'route_status': route['status'],
                           'instruction_id': condition['instruction_id'], 'goal': marker['outcome']['original_task_success']})
    return {'bank_sha256': bank['input_sha256'], 'review_candidates': examples, 'conditions': conditions}


def summarize(artifact, review):
    candidates = read(artifact)
    require(review['candidates_sha256'] == sha256(artifact), 'Semantic judgment is bound to different candidate bytes')
    labels = review['labels']
    require(labels.keys() == candidates['review_candidates'].keys(), 'Semantic labels must cover every actual text')
    for label in labels.values():
        require(type(label['core_preserved']) is bool and type(label['explicit_constraints_preserved']) is bool
                and isinstance(label['reason'], str) and bool(label['reason'].strip()), 'Each review needs two booleans and a reason')
    counts = defaultdict(lambda: {'conditions': 0, 'core': 0, 'strict': 0, 'goal': 0, 'core_and_goal': 0})
    for row in candidates['conditions']:
        label = labels.get(row['review_id'], {})
        core = label.get('core_preserved', False)
        strict = core and label.get('explicit_constraints_preserved', False)
        for key in ('all', row['instruction_id']):
            counter = counts[key]
            counter['conditions'] += 1
            counter['core'] += core
            counter['strict'] += strict
            counter['goal'] += row['goal']
            counter['core_and_goal'] += core and row['goal']
    return {'review_candidates': len(labels), 'review_candidate_core_kept': sum(r['core_preserved'] for r in labels.values()),
            'counts_by_instruction': dict(counts), 'candidates_sha256': review['candidates_sha256']}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['extract', 'summarize'])
    parser.add_argument('--run', type=Path)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.operation == 'extract':
        require(args.run is not None, '--run is required')
        result = collect(args.run)
    else:
        require(args.candidates is not None and args.review is not None, 'Both --candidates and --review are required')
        result = summarize(args.candidates, read(args.review))
    write(args.output, result)


if __name__ == '__main__':
    main()
