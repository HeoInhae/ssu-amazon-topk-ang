"""Retrieve candidates from overlapping review periods and recurring co-reviewers."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from numba import njit


def boundary_candidates(fit):
    """Look for missing events up to two positions beyond a matched activity period."""
    keys = ['item_id', 'timestamp']
    repeated = fit.loc[fit.duplicated(keys, keep=False), ['user_id', *keys]]
    matches = defaultdict(list)
    for (item, timestamp), rows in repeated.groupby(keys):
        for pair in combinations(sorted(rows.user_id.unique()), 2):
            matches[pair].append((item, timestamp))
    histories = {u: rows.sort_values('timestamp') for u, rows in
                 fit[fit.user_id.isin(repeated.user_id)].groupby('user_id')}
    neighbors = defaultdict(set)
    for (u, v), common in matches.items():
        if len({i for i, _ in common}) >= 3:
            neighbors[u].add(v)
            neighbors[v].add(u)

    eligible = defaultdict(dict)
    for target, sources in neighbors.items():
        own = histories[target]
        seen = set(own.item_id)
        start, end = own.timestamp.min(), own.timestamp.max()
        for source in sorted(sources):
            common = matches[tuple(sorted((source, target)))]
            times = [t for _, t in common]
            first, last = min(times), max(times)
            events = histories[source]
            dates = events.timestamp.to_numpy()
            left = int(np.searchsorted(dates, start))
            right = int(np.searchsorted(dates, end, side='right'))
            # Other matching segments can immediately precede or follow this one.
            sibling_periods = [(histories[w].timestamp.min(), histories[w].timestamp.max())
                               for w in neighbors[source] if w != target]
            ids = events.item_id.to_numpy()
            for index in range(max(0, left - 2), min(len(events), right + 2)):
                item, t = int(ids[index]), int(dates[index])
                if item in seen or first <= t <= last:
                    continue
                depth = max(left - index, index - right + 1, 0)
                if depth and any(a <= t <= b for a, b in sibling_periods):
                    continue
                gap = min(abs(t - first), abs(t - last))
                key = (depth, gap)
                if item not in eligible[target] or key < eligible[target][item]:
                    eligible[target][item] = key
    return eligible


def extend(old, trusted, proposed):
    """Keep v33's exact matches and replace only the lowest remaining recommendations."""
    fresh = [i for i in dict.fromkeys(proposed) if i not in old]
    replaceable = [i for i in reversed(old) if i not in trusted and i not in proposed]
    dropped = set(replaceable[:len(fresh)])
    return [i for i in old if i not in dropped] + fresh[:len(dropped)]


def boundary_items(candidates, depth):
    return [i for i in sorted(candidates, key=lambda i: (*candidates[i], i))
            if candidates[i][0] <= depth]


@njit
def peer_scores(items, times, starts, buyers, buyer_times, item_starts, limit=6):
    n_users = len(starts) - 1
    n_items = len(item_starts) - 1
    out = np.full((n_users, limit), -1, np.int32)
    strength = np.zeros((n_users, limit), np.float32)
    support = np.zeros((n_users, limit), np.int32)
    # Linked lists collect shared anchors separately for each target and peer.
    head = np.full(n_users, -1, np.int32)
    peers = np.empty(n_users, np.int32)
    matched = np.zeros(n_users, np.int32)
    votes = np.zeros(n_items, np.float64)
    supporters = np.zeros(n_items, np.int32)
    has_repeat = np.zeros(n_items, np.int32)
    touched = np.empty(n_items, np.int32)
    seen = np.full(n_items, -1, np.int32)
    for u in range(n_users):
        n_peers = 0
        anchors = []
        weights = []
        previous = []
        for j in range(starts[u], starts[u + 1]):
            item, t = items[j], times[j]
            seen[item] = u
            lo, hi = item_starts[item], item_starts[item + 1]
            dates = buyer_times[lo:hi]
            a = lo + np.searchsorted(dates, t - 7.)
            b = lo + np.searchsorted(dates, t + 7., side='right')
            for k in range(a, b):
                v = buyers[k]
                if v == u:
                    continue
                if head[v] < 0:
                    peers[n_peers] = v
                    n_peers += 1
                dt = abs(t - buyer_times[k])
                previous.append(head[v])
                head[v] = len(anchors)
                anchors.append(buyer_times[k])
                # An event with few contemporary buyers identifies a peer more precisely.
                weights.append(np.exp(-dt / 3.) / np.sqrt(max(1, b - a - 1)))
                matched[v] += 1
        n_touched = 0
        for p in range(n_peers):
            v = peers[p]
            for j in range(starts[v], starts[v + 1]):
                item, t = items[j], times[j]
                if seen[item] == u:
                    continue
                idx = head[v]
                weight = 0.
                while idx >= 0:
                    lag = abs(t - anchors[idx])
                    if lag < 60.:
                        weight += weights[idx] * np.exp(-lag / 14.)
                    idx = previous[idx]
                if weight <= .02:
                    continue
                if supporters[item] == 0:
                    touched[n_touched] = item
                    n_touched += 1
                supporters[item] += 1
                has_repeat[item] = max(has_repeat[item], matched[v])
                votes[item] += weight * min(3, matched[v])
            head[v] = -1
            matched[v] = 0
        for j in range(n_touched):
            i = touched[j]
            if supporters[i] >= 2 or has_repeat[i] >= 2:
                value = votes[i]
                for pos in range(limit):
                    if value > strength[u, pos] or (value == strength[u, pos] and i < out[u, pos]):
                        for k in range(limit - 1, pos, -1):
                            out[u, k] = out[u, k-1]
                            strength[u, k] = strength[u, k-1]
                            support[u, k] = support[u, k-1]
                        out[u, pos] = i
                        strength[u, pos] = value
                        support[u, pos] = supporters[i]
                        break
            supporters[i] = 0
            has_repeat[i] = 0
            votes[i] = 0.
    return out, strength, support


def synchronized_peers(fit, shape):
    by_user = fit.sort_values(['user_id', 'timestamp'])
    by_item = fit.sort_values(['item_id', 'timestamp'])
    def ptr(series, n):
        return np.r_[0, np.bincount(series, minlength=n).cumsum()]
    day = 86400000.
    return peer_scores(by_user.item_id.to_numpy(), by_user.timestamp.to_numpy() / day,
                       ptr(by_user.user_id, shape[0]), by_item.user_id.to_numpy(),
                       by_item.timestamp.to_numpy() / day, ptr(by_item.item_id, shape[1]))
