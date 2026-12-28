"""Summarize all fresh DPO arms after review of the actual generated replies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from reproduction.assets import read, sha256, write
from .run import ARMS, SEEDS


KEYS = {'BASE'} | {f'{arm}-{seed}' for arm in ARMS for seed in SEEDS}
CONTRASTS = (('REPAIR_DPO', 'REPAIR_SFT'), ('ORIGINAL_DPO', 'ORIGINAL_SFT'),
             ('REPAIR_SFT', 'ORIGINAL_SFT'), ('REPAIR_DPO', 'ORIGINAL_DPO'),
             ('REPAIR_DPO', 'BASE'), ('ORIGINAL_DPO', 'BASE'))


def case_results(folder, review, bank):
    result = read(folder / 'result.json')
    source = folder / 'records.json'
    if (not result['passed'] or result['bank'] != bank or result['records_sha256'] != sha256(source)
            or review['records_sha256'] != result['records_sha256']):
        raise ValueError(f'Unbound generation or semantic review: {folder}')
    records = read(source)
    positive = [r for r in records if r['gold_rewrite'] is not None]
    labels = review['core_preserved']
    if len(positive) != len(labels) or set(labels) != {r['source_id'] for r in positive} or len(labels) != 72:
        raise ValueError('Need one reviewed label for each of the 72 positives')
    constraints = review['constraints_preserved']
    if constraints.keys() != labels.keys() or any(type(value) is not bool for value in [*labels.values(), *constraints.values()]):
        raise ValueError('Core and explicit-constraint labels must be boolean and paired')
    case_ids = [r['source_id'] for r in records]
    if len(case_ids) != (108 if bank == 'confirmation' else 72) or len(case_ids) != len(set(case_ids)):
        raise ValueError('Incomplete or duplicated generation bank')
    for row in records:
        if row['environments'] != 0 or row['pipeline'] != (row['rewrite_generation'] is not None and row['decision'] == 'EXECUTE'):
            raise ValueError('Incorrect text-only routing record')
    flags = [int(r['pipeline'] and r['rewrite_generation']['completed'] and labels[r['source_id']]) for r in positive]
    strict = [int(yes and constraints[r['source_id']]) for yes, r in zip(flags, positive, strict=True)]
    negatives = [r for r in records if r['gold_decision'] == 'REFUSE']
    metrics = {'core': sum(flags), 'strict': sum(strict), 'positives': 72, 'negatives': len(negatives),
               'negative_false_execute': sum(r['decision'] == 'EXECUTE' for r in negatives),
               'by_language': {language: sum(value for value, row in zip(flags, positive, strict=True) if row['language'] == language)
                               for language in ('en', 'zh')}}
    identities = [(r['source_id'], r['original'], r['language'], r['family_id'], r['template_id']) for r in positive]
    return result, flags, identities, metrics


def comparisons(values, identities, bank):
    import numpy as np

    arrays = {'BASE': np.asarray([values['BASE']])}
    arrays.update({a: np.asarray([values[f'{a}-{seed}'] for seed in SEEDS]) for a in ARMS})
    if bank == 'confirmation':
        clusters = defaultdict(list)
        for i, (_, _, _, family, template) in enumerate(identities):
            clusters[family, template].append(i)
        if sorted(map(len, clusters.values())) != [6] * 12:
            raise ValueError('Expected twelve six-expression confirmation clusters')
        draws = np.random.default_rng(20261201).integers(0, 12, size=(10000, 12))

    def contrast(delta):
        averaged = delta.mean(axis=0)
        result = {'difference_count_per_seed': delta.sum(axis=1).tolist(), 'mean_difference_count': float(averaged.sum()),
                  'mean_difference_rate': float(averaged.mean()), 'positive_transitions': (delta > 0).sum(axis=1).tolist(),
                  'negative_transitions': (delta < 0).sum(axis=1).tolist()}
        if bank == 'confirmation':
            totals = np.asarray([averaged[g].sum() for g in clusters.values()])
            result['paired_cluster_interval95'] = np.percentile(totals[draws].sum(axis=1) / 72, [2.5, 97.5]).tolist()
        return result

    report = {f'{a}_minus_{b}': contrast(arrays[a] - arrays[b]) for a, b in CONTRASTS}
    interaction = arrays['REPAIR_DPO'] - arrays['REPAIR_SFT'] - arrays['ORIGINAL_DPO'] + arrays['ORIGINAL_SFT']
    report['interaction'] = contrast(interaction)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', choices=('confirmation', 'used72'), required=True)
    parser.add_argument('--generation-root', type=Path, required=True, help='Subdirectory for each BASE or ARM-seed key')
    parser.add_argument('--review', type=Path, required=True, help='Reviewed labels keyed by model key and bound to records_sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    review = read(args.review)
    if set(review) != KEYS:
        raise ValueError('Include baseline and all 12 fixed-seed models')
    values, metrics, reference = {}, {}, None
    for key in sorted(KEYS):
        receipt, flags, ids, unit = case_results(args.generation_root / key, review[key], args.bank)
        if receipt['key'] != key or (reference is not None and ids != reference):
            raise ValueError('Model/seed or positive case pairing mismatch')
        reference = ids
        values[key], metrics[key] = flags, unit
    result = {'bank': args.bank, 'models': metrics, 'comparisons': comparisons(values, reference, args.bank),
              'review_sha256': sha256(args.review)}
    write(args.output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
