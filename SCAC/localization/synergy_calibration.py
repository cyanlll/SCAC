"""Synergy-Calibration Mechanism for proposal generation, boundary calibration, and selection (Section III-E)."""
import json
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from .scoring import (select_initial_proposal, compute_frame_similarities, compute_query_and_event_chain_scores,
                        interval_intersection, compute_temporal_iou)

def interval_union(interval1, interval2):
    """Compute the enclosing union of two intervals."""
    start = min(interval1[0], interval2[0])
    end = max(interval1[1], interval2[1])
    return torch.tensor([start, end], dtype=torch.float64)

def composite_matching_score(up, up_i):
    """Compute inside-minus-outside mean scores (Eq. 11), retaining existing boundary guards."""
    start = max(0, int(up_i[0]))
    end = min(up.shape[0] - 1, int(up_i[1]))
    up_initial = up[start:end + 1]
    if start > end or up_initial.numel() == 0:
        return up.new_tensor(torch.finfo(up.dtype).min)
    up_initial_score = up_initial.sum() / up_initial.shape[0]
    if up_initial.shape[0] == up.shape[0]:
        return up_initial_score
    up_initial_score = up_initial_score - (up.sum() - up_initial.sum()) / (up.shape[0] - up_initial.shape[0])
    return up_initial_score

def fuzzy_interval_synergistic_calibration(ib, ic, sb , sc, duration, stride, st, io, cc):
    """Refine fuzzy interval boundaries (III-E2) and perform Comparison Selection (III-E3).

    Return the selected interval and its composite matching score; the caller adds
    the retrieval score to form the final score in Eq. (19).
    """

    interval1 = torch.from_numpy(ib).squeeze(0)

    interval2 = torch.from_numpy(ic).squeeze(0)
    interval1[:2] = interval1[:2] / duration
    interval2[:2] = interval2[:2] / duration

    sG = sb.squeeze(0)
    sS = sc.squeeze(0)

    IG = interval1[:2]
    IS = interval2[:2]

    length = sG.shape[0]
    IG_f = torch.round(interval1[:2] * length)
    IS_f = torch.round(interval2[:2] * length)

    U = interval_union(IG, IS)
    J, flag1, flag2 = interval_intersection(IG, IS)
    num_k = 4

    if J is not None and not torch.equal(U, J):
        pd = (J[1] - J[0]) / (U[1] - U[0])
        if pd >= io:

            for _ in range(1):
                if IG_f[0] > IS_f[0]:
                    flag1 = 2
                else:
                    flag1 = 1
                if IG_f[0] == IS_f[0]:
                    flag1 = 0
                if IG_f[1] > IS_f[1]:
                    flag2 = 1
                else:
                    flag2 = 2
                if IG_f[1] == IS_f[1]:
                    flag2 = 0

                if flag1 != 0:
                    lsp = int(min(IG_f[0], IS_f[0]))
                    lep = int(max(IG_f[0], IS_f[0]))

                    if flag1 == 1:
                        up = sG
                        down = sS
                        up_i = IG_f.type(torch.int).tolist()
                        down_i = IS_f.type(torch.int).tolist()
                    if flag1 == 2:
                        up = sS
                        down = sG
                        up_i = IS_f.type(torch.int).tolist()
                        down_i = IG_f.type(torch.int).tolist()
                    up_initial_score = composite_matching_score(up, up_i)
                    down_initial_score = composite_matching_score(down,  [up_i[0], down_i[1]])
                    num = num_k
                    for stamp1 in range(lsp, lep, st):
                        stamp1 = stamp1 + st
                        s1 = composite_matching_score(up, [stamp1 + st, up_i[1]])
                        s2 = composite_matching_score(down, [stamp1 + st, down_i[1]])

                        if (up_initial_score - s1 - (down_initial_score - s2)) > 0:

                            if num == 0:
                                break
                            num = num - 1
                    if flag1 == 1:
                        IG_f[0] = stamp1
                        up_i = IG_f.type(torch.int).tolist()
                        down_i = IS_f.type(torch.int).tolist()
                    if flag1 == 2:
                        IS_f[0] = stamp1
                        up_i = IS_f.type(torch.int).tolist()
                        down_i = IG_f.type(torch.int).tolist()

                    up_initial_score = composite_matching_score(up,  [down_i[0], up_i[1]])
                    down_initial_score = composite_matching_score(down, down_i)
                    num = num_k
                    for stamp in range(lep, lsp, -st):
                        stamp = stamp- st
                        s1 = composite_matching_score(up, [stamp - st, up_i[1]])
                        s2 = composite_matching_score(down, [stamp - st, down_i[1]])
                        if ((down_initial_score - s2) - (up_initial_score - s1)) > 0:
                            if num == 0:
                                break
                            num = num - 1

                    if flag1 == 1:
                        IS_f[0] = stamp

                    if flag1 == 2:
                        IG_f[0] = stamp

                if flag2 != 0:
                    rsp = int(max(IG_f[1], IS_f[1]))
                    rep = int(min(IG_f[1], IS_f[1]))
                    if flag2 == 1:
                        up = sG
                        down = sS
                        up_i = IG_f.type(torch.int).tolist()
                        down_i = IS_f.type(torch.int).tolist()
                    if flag2 == 2:
                        up = sS
                        down = sG
                        up_i = IS_f.type(torch.int).tolist()
                        down_i = IG_f.type(torch.int).tolist()

                    up_initial_score = composite_matching_score(up, up_i)
                    down_initial_score = composite_matching_score(down, [down_i[0], up_i[1]])
                    num = num_k
                    for stamp in range(rsp, rep, -st):
                        stamp = stamp - st
                        s1 = composite_matching_score(up, [up_i[0], stamp - st])
                        s2 = composite_matching_score(down, [down_i[0], stamp - st])
                        if (up_initial_score - s1 - (down_initial_score - s2)) > 0:
                            if num == 0:
                                break
                            num = num - 1
                    if flag2 == 1:
                        IG_f[1] = stamp
                        up_i = IG_f.type(torch.int).tolist()
                        down_i = IS_f.type(torch.int).tolist()
                    if flag2 == 2:
                        IS_f[1] = stamp
                        up_i = IS_f.type(torch.int).tolist()
                        down_i = IG_f.type(torch.int).tolist()
                    up_initial_score = composite_matching_score(up, [up_i[0], down_i[1]])
                    down_initial_score = composite_matching_score(down, down_i)
                    num = num_k
                    for stamp in range(rep, rsp, st):
                        stamp = stamp+ st
                        s1 = composite_matching_score(up, [up_i[0], stamp + st])
                        s2 = composite_matching_score(down, [down_i[0], stamp + st])
                        if ((down_initial_score - s2) - (up_initial_score - s1)) > 0:
                            if num == 0:
                                break
                            num = num - 1
                    if flag2 == 1:
                        IS_f[1] = stamp
                    if flag2 == 2:
                        IG_f[1] = stamp

    score_G = composite_matching_score(sG, IG_f.type(torch.int).tolist())
    score_S = composite_matching_score(sS, IS_f.type(torch.int).tolist())
    if composite_matching_score(sG, IG_f.type(torch.int).tolist()) > composite_matching_score(sS, IS_f.type(torch.int).tolist()):

        pred_i = np.append(((IG_f / length) * duration).numpy(), 1).reshape(1, 3)
        score_score = score_G
    else:

        pred_i = np.append(((IS_f / length) * duration).numpy(), 1).reshape(1, 3)
        score_score = score_S

    return pred_i, score_score


def _read_queries(query_chain_root):
    records = []
    with open(query_chain_root, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or len(record) != 1:
                raise ValueError(f"{query_chain_root}:{line_number}: expected one video per JSONL record")
            video_name, data = next(iter(record.items()))
            if data['duration'] <= 0:
                raise ValueError(f"Nonpositive duration for {video_name}")
            if len(data['sentences']) != len(data['response']):
                raise ValueError(f"Sentence/event-chain count mismatch for {video_name}")
            records.append((video_name, data))
    return records


def _query_filenames(video_name, sentence_index, response):
    return [f"{video_name}_s_{sentence_index}.npy"] + [
        f"{video_name}_{sentence_index}_{j}.npy" for j in range(len(response))
    ]


def _branch_scores(video_feature, filenames, dataset_name, query_features, device):
    qc_scores = [
        compute_frame_similarities(video_feature, filename, dataset_name,
                    query_features=query_features, device=device)
        for filename in filenames
    ]
    tensor = torch.stack(qc_scores).squeeze(1)
    _, sentence_scores, event_scores = compute_query_and_event_chain_scores(tensor)
    return sentence_scores.unsqueeze(0), event_scores.unsqueeze(0)


def _interval_record(video_name, i, re_video_name, data):
    return {
        "name": f"{video_name}${i}${re_video_name}",
        "data": [list(map(float, data[0])), list(map(float, data[1]))],
    }


def append_interval_record(video_name, i, re_video_name, data, path):
    with open(path, "a", encoding="utf-8") as destination:
        destination.write(json.dumps(_interval_record(video_name, i, re_video_name, data),
                                     ensure_ascii=False) + "\n")


def generate_candidate_proposals(query_chain_root, dataset_name, similarity_scores_all, stride, max_stride,
             logging, save_root, *, video_features, query_features, device="cuda"):
    """Generate query and event-chain candidate proposals (III-E1) for synergy_calibration_localization.

    The entry point truncates similarity_scores_all to the top 200. Preserve the
    original evaluation protocol: process only queries whose ground-truth video
    is among the candidates, using its duration and frame count for proposals.
    Overwrite this stage's output on every run to avoid appending stale records.
    """
    records = _read_queries(query_chain_root)
    output = Path(save_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as destination:
        for video_name, data in tqdm(records, desc="Candidate intervals"):
            video_feature = np.load(Path(video_features) / f"{video_name}.npy")
            for i in range(len(data['sentences'])):
                rr = similarity_scores_all.get(f"{video_name}_{i}")
                if rr is None or video_name not in [item[0] for item in rr]:
                    continue
                filenames = _query_filenames(video_name, i, data['response'][i])
                for re_video_name, _ in rr:
                    re_video_feature = np.load(Path(video_features) / f"{re_video_name}.npy")
                    score_b, score_c = _branch_scores(
                        re_video_feature, filenames, dataset_name, query_features, device)
                    limit = int(video_feature.shape[0] * max_stride)
                    proposals_b = select_initial_proposal(score_b, data['duration'], stride, limit)
                    proposals_c = select_initial_proposal(score_c, data['duration'], stride, limit)
                    record = _interval_record(video_name, i, re_video_name,
                                              (proposals_b, proposals_c))
                    destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
    logging.info("Wrote %s candidate interval records to %s", written, output)
    return 0


def synergy_calibration_localization(query_chain_root, dataset_name, similarity_scores_all, stride, max_stride,
              logging, st, io, cc, *, video_features, query_features, interval_path,
              device="cuda", return_details=False):
    """Apply synergy calibration and Comparison Selection (III-E2/E3), then evaluate R@K/IoU.

    By default, return query_id -> top-100 video IDs. With return_details=True,
    also return predicted intervals and metrics. Metrics are fractions from 0 to 1;
    the denominator includes all queries present in retrieval results, including misses.
    Retain max_stride and cc for the original interface; final localization does not use them.
    """
    if st <= 0:
        raise ValueError("st must be a positive integer")
    records = _read_queries(query_chain_root)
    name_dict = {}
    with open(interval_path, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                record = json.loads(line)
                name_dict[record['name']] = record['data']

    top_ks = (1, 5, 10, 20, 50, 100)
    thresholds = (0.3, 0.5, 0.7)
    ious = {k: [] for k in top_ks}
    rankings = {}
    predictions = {}
    total_queries = 0
    missing_queries = 0

    for video_name, data in tqdm(records, desc="Localization"):
        for i in range(len(data['sentences'])):
            total_queries += 1
            query_id = f"{video_name}_{i}"
            rr = similarity_scores_all.get(query_id)
            if rr is None:
                missing_queries += 1
                continue
            pred_dict = {}
            if video_name in [item[0] for item in rr]:
                filenames = _query_filenames(video_name, i, data['response'][i])
                for re_video_name, retrieval_score in rr:
                    key = f"{video_name}${i}${re_video_name}"
                    if key not in name_dict:
                        raise ValueError(f"Missing candidate interval {key}; rerun the candidate stage")
                    interval = name_dict[key]
                    re_video_feature = np.load(Path(video_features) / f"{re_video_name}.npy")
                    score_b, score_c = _branch_scores(
                        re_video_feature, filenames, dataset_name, query_features, device)
                    proposals_b = np.array(interval[0])
                    proposals_c = np.array(interval[1])
                    pred_i, localization_score = fuzzy_interval_synergistic_calibration(
                        proposals_b, proposals_c, score_b, score_c,
                        data['duration'], stride, st, io, cc)
                    pred_dict[re_video_name] = (pred_i, localization_score + retrieval_score)

                sorted_items = sorted(pred_dict.items(), key=lambda item: float(item[1][1]), reverse=True)
                rankings[query_id] = [name for name, _ in sorted_items[:100]]
                predictions[query_id] = [
                    {"video_id": name, "start": float(pred[0][0, 0]),
                     "end": float(pred[0][0, 1]), "score": float(pred[1])}
                    for name, pred in sorted_items[:100]
                ]
            else:
                sorted_items = []
                predictions[query_id] = []

            gt = data['timestamps'][i]
            for k in top_ks:
                top_candidates = dict(sorted_items[:k])
                value = float(compute_temporal_iou(top_candidates[video_name][0], gt)[0]) if video_name in top_candidates else 0.0
                ious[k].append(max(value, 0.0))

    evaluated_queries = len(ious[1])
    metrics = {
        "scale": "fraction",
        "total_queries": total_queries,
        "evaluated_queries": evaluated_queries,
        "missing_retrieval_queries": missing_queries,
        "top_k": {},
    }
    for k in top_ks:
        values = np.asarray(ious[k])
        miou = float(values.mean()) if evaluated_queries else 0.0
        recalls = {
            str(threshold): float((values >= threshold).mean()) if evaluated_queries else 0.0
            for threshold in thresholds
        }
        metrics['top_k'][str(k)] = {"mIoU": miou, "recall": recalls}
        print(f"mIoU@{k}: {miou}")
        logging.info("mIoU@%s: %s", k, miou)
        for threshold, recall in recalls.items():
            print(f"R{k}@{threshold}: {recall}")
            logging.info("R%s@%s: %s", k, threshold, recall)
    if return_details:
        return {"rankings": rankings, "predictions": predictions, "metrics": metrics}
    return rankings
