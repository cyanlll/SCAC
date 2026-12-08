"""Event-chain-based cross-modal retrieval (Section III-D), preserving the supplied BLIP1 scoring."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


def compute_cosine_similarity(array_m, array_n):
    a_norm = array_m / np.linalg.norm(array_m, axis=1, keepdims=True)
    b_norm = array_n / np.linalg.norm(array_n, axis=1, keepdims=True)
    return np.einsum("id,jd->ij", a_norm, b_norm)


def video_id_sort_key(key):
    first = key[0]
    if first.isalpha() and first.isupper():
        return (0, first)
    if first.isdigit():
        return (1, int(first))
    return (2, first)


def _load_blip_feature(path):
    feature = np.load(path, allow_pickle=False)
    if feature.ndim != 2 or feature.shape[0] == 0 or feature.shape[1] == 0:
        raise ValueError(f"Expected a two-dimensional BLIP1 feature; got {feature.shape}: {path}")
    if not np.isfinite(feature).all() or (np.linalg.norm(feature, axis=1) == 0).any():
        raise ValueError(f"Feature contains nonfinite values or zero vectors: {path}")
    return feature


def event_chain_cross_modal_retrieval(query_file, video_file):
    """Rank videos by event-chain cross-modal scores (Section III-D).

    Return mes, r1, r5, r10, r20, r50, r100, and similarity_scores_all."""
    query_features = defaultdict(list)
    query_sentence = {}
    for path in sorted(Path(query_file).glob("*.npy")):
        key = path.stem
        feature = _load_blip_feature(path)
        if key.rsplit("_", 1)[0].endswith("_s"):
            query_id = key.rsplit("_", 2)[0] + "_" + key.rsplit("_", 1)[1]
            query_sentence[query_id] = feature
        else:
            query_features[key.rsplit("_", 1)[0]].append(feature)

    video_features = defaultdict(list)
    for path in sorted(Path(video_file).glob("*.npy")):
        feature = _load_blip_feature(path)
        if feature.shape[0] != 2:
            raise ValueError(f"Video event features must contain two rows: event text and representative-frame visual features: {path}")
        video_features[path.stem.rsplit("_", 1)[0]].append(feature[1].reshape(1, -1))

    if not query_features or not video_features:
        raise ValueError("No usable .npy features found in the query-chain or video-chain directory")
    missing = set(query_features) - set(query_sentence)
    if missing:
        raise ValueError(f"Missing original query-sentence features matching *_s_*.npy: {sorted(missing)[:5]}")
    video_features = {
        key: np.concatenate(video_features[key], axis=0)
        for key in sorted(video_features, key=video_id_sort_key)
    }

    cutoffs = (1, 5, 10, 20, 50, 100)
    rankings = {cutoff: {} for cutoff in cutoffs}
    similarity_scores_all = {}
    for query_id in tqdm(query_features, desc="Retrieve"):
        events = np.concatenate(query_features[query_id], axis=0)
        scores = {}
        for video_id, video_events in video_features.items():
            query_scores = np.max(compute_cosine_similarity(events, video_events), axis=1)
            sentence_scores = compute_cosine_similarity(query_sentence[query_id], video_events)
            # Preserve the supplied mean over the sorted two-dimensional score slice; Eq. (5) uses a maximum.
            sentence_score = np.mean(np.sort(sentence_scores)[-5:])
            scores[video_id] = np.mean(query_scores) - np.var(query_scores) + sentence_score
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        similarity_scores_all[query_id] = ranked
        for cutoff in cutoffs:
            rankings[cutoff][query_id] = ranked[:cutoff]

    recalls = []
    for cutoff in cutoffs:
        correct = sum(
            query_id.rsplit("_", 1)[0] in [video_id for video_id, _ in ranked]
            for query_id, ranked in rankings[cutoff].items()
        )
        recall = round(correct / len(query_features) * 100, 1)
        recalls.append(recall)
        print(f"R@{cutoff}: {recall}")
    message = "_".join(str(recall) for recall in recalls)
    return message, *(rankings[cutoff] for cutoff in cutoffs), similarity_scores_all
