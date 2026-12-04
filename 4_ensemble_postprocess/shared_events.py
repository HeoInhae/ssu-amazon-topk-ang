"""Retrieve from repeated, exact (catalogue item, review timestamp) matches in observed purchases."""
from collections import defaultdict
from itertools import combinations
import json

import numpy as np
import pandas as pd


def review_text_rows(path):
    rows = []
    with path.open() as stream:
        for record in map(json.loads, stream):
            text = ' '.join((record['text'] or '').lower().split())
            if len(text) >= 45:
                rows.append((record['user_id'], record['item_id'], text))
    return pd.DataFrame(rows, columns=['user_id', 'item_id', 'text'])


def retrieve_text_pairs(fit, reviews):
    """Check if independently repeated review text identifies related product listings."""
    observed = fit[['user_id', 'item_id']].merge(reviews, on=['user_id', 'item_id'])
    copied = observed[observed.duplicated(['user_id', 'text'], keep=False)]
    buyers, texts = defaultdict(set), defaultdict(set)
    for (user, text), group in copied.groupby(['user_id', 'text']):
        if len(group) <= 8:
            for pair in combinations(sorted(group.item_id.unique()), 2):
                buyers[pair].add(user)
                texts[pair].add(text)
    pairs = [p for p in buyers if len(buyers[p]) >= 2 and len(texts[p]) >= 2]
    owners = fit.groupby('item_id').user_id.apply(set).to_dict()
    proposals = defaultdict(dict)
    for left, right in pairs:
        shared = len(owners[left] & owners[right])
        for source, target in [(left, right), (right, left)]:
            confidence = shared / len(owners[source])
            if confidence >= .1:
                for user in owners[source] - owners[target]:
                    proposals[user][target] = max(confidence, proposals[user].get(target, 0.))
    result = {}
    for user, scores in proposals.items():
        item = max(scores, key=scores.get)
        result[user] = {item: (scores[item], 0)}
    return result, len(pairs)


def retrieve_shared(fit):
    keys = ['item_id', 'timestamp']
    repeated = fit.loc[fit.duplicated(keys, keep=False), ['user_id', *keys]]
    matches = defaultdict(list)
    for (item, timestamp), rows in repeated.groupby(keys):
        for pair in combinations(sorted(rows.user_id.unique()), 2):
            matches[pair].append((item, timestamp))
    histories = {u: g for u, g in fit[fit.user_id.isin(repeated.user_id)].groupby('user_id')}
    proposals = defaultdict(dict)
    links = 0
    for (a, b), events in matches.items():
        if len({i for i, _ in events}) < 3:
            continue
        links += 1
        times = np.array(sorted(t for _, t in events))
        for user, source in [(a, b), (b, a)]:
            seen = set(histories[user].item_id)
            source_history = histories[source]
            source_window = source_history[source_history.timestamp.between(times[0], times[-1])]
            for item, t in source_window[['item_id', 'timestamp']].itertuples(index=False):
                if item in seen:
                    continue
                # Several supporting histories outrank one. Break ties by temporal proximity.
                votes, nearest = proposals[user].get(item, (0, np.inf))
                proposals[user][item] = (votes + 1, min(nearest, int(np.abs(times - t).min())))
    return proposals, links


def recommend(user, baseline, proposals):
    old = list(map(int, baseline))
    candidates = proposals.get(user, {})
    if not candidates:
        return old
    rank = {item: j for j, item in enumerate(old)}
    ordered = sorted(candidates, key=lambda i: (-candidates[i][0], rank.get(i, 20), candidates[i][1], i))
    return (ordered + [i for i in old if i not in candidates])[:20]


def delta_report(users, baseline, proposals, hidden):
    gt = hidden.groupby('user_id').item_id.apply(set).to_dict()
    swaps = gains = losses = changed = available = overlap = 0
    for u, old in zip(users, baseline):
        if u not in proposals:
            continue
        available += 1
        old_set = set(old)
        predicted = set(recommend(u, old, proposals))
        adds, drops = predicted - old_set, old_set - predicted
        labels = gt.get(u, set())
        changed += bool(adds)
        swaps += len(adds)
        gains += len(adds & labels)
        losses += len(drops & labels)
        overlap += len(old_set & labels)
    return dict(covered_users=available, changed_users=changed, replacements=swaps, added_hits=gains,
                dropped_hits=losses, delta_hits=gains - losses, original_hits_on_covered_users=overlap)
