"""Compute similarities, candidate intervals, and branch aggregation using the original formulas."""
import torch.nn.functional as F
import torch
import numpy as np
import os

def compute_temporal_iou(candidates, gt):
    start, end = candidates[:,0], candidates[:,1]
    s, e = gt[0], gt[1]
    inter = np.minimum(end, e) - np.maximum(start, s)
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter.clip(min=0) / (union + 1e-10)

def select_proposal(inputs, gamma=0.6):
    weights = inputs[:, -1].clip(min=0)
    proposals = inputs[:, :-1]
    scores = np.zeros_like(weights)

    for j in range(scores.shape[0]):
        iou = compute_temporal_iou(proposals, proposals[j])
        scores[j] += (iou ** gamma * weights).sum()

    idx = np.argsort(-scores)
    return inputs[idx]

def compute_tensor_temporal_iou(candidates, gt):
    start, end = candidates[:,0], candidates[:,1]
    s, e = gt[0].float(), gt[1].float()
    inter = end.min(e) - start.max(s)
    union = end.max(e) - start.min(s)
    return inter.clamp(min=0) / union

def temporal_non_maximum_suppression(moments, scores, pre_mom, thresh):
    scores, ranks = scores.sort(descending=True)
    moments = moments[ranks]
    pre_mom = pre_mom[ranks]
    suppressed = ranks.zero_().bool()
    numel = suppressed.numel()
    for i in range(numel - 1):
        if suppressed[i]:
            continue
        mask = compute_tensor_temporal_iou(moments[i+1:], moments[i]) > thresh
        suppressed[i+1:][mask] = True
    return moments[~suppressed], pre_mom[~suppressed], scores[~suppressed]

def get_dynamic_scores(scores, stride, masks, ths=0.0005, sigma=1):
    def gaussian_kernel(size, sigma=1):
        size = int(size) // 2
        x = np.arange(-size, size + 1)
        normal = 1 / (np.sqrt(2.0 * np.pi) * sigma)
        g = np.exp(-x ** 2 / (2.0 * sigma ** 2)) * normal
        return g

    def exceeds_dynamic_threshold(f, f1, f2, ths):
        return (((3 * f) > ths) | ((2 * f + f1) > ths) | ((f + f1 + f2) > ths))

    gstride = min(stride - 2, 3)
    if (stride < 3):
        gkernel = torch.ones((1, 1, 1)).to(scores.device)
    else:
        gkernel = gaussian_kernel(gstride, sigma)
        gkernel = torch.from_numpy(gkernel).float().to(scores.device)
        gkernel = gkernel.view(1, 1, -1)
    gscore = F.conv1d(scores.view(-1, 1, scores.size(-1)), gkernel).view(scores.size(0), -1)

    diffres = torch.diff(gscore).to(scores.device)
    pad_left = torch.zeros((diffres.size(0), (masks.size(-1) - diffres.size(-1)) // 2)).to(scores.device)
    pad_right = torch.zeros((diffres.size(0), masks.size(-1) - diffres.size(-1) - pad_left.size(-1))).to(scores.device)
    diffres = torch.cat((pad_left, diffres, pad_right), dim=-1) * masks

    dynamic_scores = np.zeros((diffres.size(0), diffres.size(-1)))
    dynamic_idxs = np.zeros((diffres.size(0), diffres.size(-1)))

    for idx in range(diffres.size(0)):
        f1 = f2 = f3 = 0
        d_score = 0
        d_idx = 0
        for i in range(diffres.size(-1)):
            f3 = f2
            f2 = f1
            f1 = diffres[idx][i]
            if exceeds_dynamic_threshold(f1, f2, f3, ths):
                d_score += max(3 * f1, 2 * f1 + f2, f1 + f2 + f3)
            else:
                d_idx = i
                d_score = 0

            dynamic_idxs[idx][i] = d_idx / scores.size(-1)
            dynamic_scores[idx][i] = d_score

    dynamic_idxs = torch.from_numpy(dynamic_idxs).to(scores.device)
    dynamic_scores = torch.from_numpy(dynamic_scores).to(scores.device)

    return dynamic_idxs, dynamic_scores

def temporal_gaussian_1d(x, sigma=1):
    if x.numel() == 0:
        return torch.zeros_like(x)
    radius = min(int(len(x)/2), int(round(3)))
    t = torch.arange(-radius, radius + 1, device=x.device)
    kernel = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    pad = radius
    x_padded = torch.nn.functional.pad(x.unsqueeze(0), (pad, pad), mode='reflect')
    smoothed = torch.nn.functional.conv1d(
        x_padded.unsqueeze(1),
        kernel.unsqueeze(0).unsqueeze(1),
        groups=1
    )
    return smoothed.squeeze(0).squeeze(0)

def generate_sliding_window_proposals(scores, stride, max_stride, nms_thresh=0.3):
    """Score sliding-window proposals and retain the best interval (Section III-E1)."""
    masks = (scores > 0.2).float()
    scores = scores * masks
    stride = max(1, min(stride, scores.size(-1)//2))

    flattened_proposals = []
    flattened_scores = []
    flattened_prefix = []
    flattened_prescore = []

    buchang = int((min(scores.size(-1) + 1, max_stride + 1) - stride)/10)
    if buchang <= 0:
        buchang = 1

    for kernel_size in range(stride, min(scores.size(-1)+1, max_stride+1), buchang):
        kernel = torch.ones((1, 1, kernel_size), device=scores.device, dtype=scores.dtype)
        inner_sum = F.conv1d(scores.view(-1, 1, scores.size(-1)), kernel).view(scores.size(0), -1)
        inner_num = F.conv1d(masks.view(-1, 1, masks.size(-1)), kernel).view(masks.size(0), -1)
        outer_sum = (scores * masks).sum(dim=-1, keepdim=True) - inner_sum
        outer_num = masks.sum(dim=-1, keepdim=True) - inner_num
        static_scores = inner_sum / inner_num - outer_sum / outer_num

        proposals = torch.arange(0, static_scores.size(-1)).to(scores.device)
        proposals = torch.stack([proposals, proposals + kernel_size], dim=-1) / scores.size(-1)

        for idx in range(static_scores.size(0)):
            mask = static_scores[idx] > -1e3
            if idx >= len(flattened_proposals):
                flattened_proposals.append(proposals[mask])
                flattened_scores.append(static_scores[idx][mask])

            else:
                flattened_proposals[idx] = torch.concat([flattened_proposals[idx], proposals[mask]], dim=0)
                flattened_scores[idx] = torch.concat([flattened_scores[idx], static_scores[idx][mask]], dim=0)

    filtered_proposals = []
    filtered_scores = []
    filtered_prefix = []
    for idx in range(len(flattened_proposals)):
        if len(flattened_proposals[idx]) > 0:
            a, b = torch.max(flattened_scores[0], dim=0)
            c = flattened_proposals[0][b]
            filtered_proposals.append(c)

        else:
            filtered_proposals.append([])
            filtered_scores.append([])
            filtered_prefix.append([])

    return filtered_proposals

def select_initial_proposal(scores, duration, stride, max_stride):
    """Select the initial proposal and convert its boundaries to seconds (Section III-E1)."""
    answer = []
    an_temp = {}

    proposals = generate_sliding_window_proposals(scores, stride, max_stride)

    if not proposals or len(proposals[0]) == 0:

        static_pred = [torch.tensor([0.0, 0.0])]

    else:
        static_pred = [proposals[0][:10] * duration]

    return np.array(static_pred[0].to("cpu"))

def compute_query_and_event_chain_scores(scores: torch.Tensor) -> torch.Tensor:
    """Compute query and event-chain frame scores for proposal generation (III-E1).

    Preserve the supplied event-score mean; Eq. (9) in the paper uses a maximum.
    """

    tq, tf = scores.shape

    if tq > 1:
        prescore = torch.mean(scores[1:], dim=0) + scores[0]
    else:
        prescore = scores[0].clone()

    event_scores = torch.mean(scores[1:], dim=0) if tq > 1 else scores[0].clone()
    return prescore, scores[0], event_scores

def compute_frame_similarities(video_features, sentences, dataset=None, *, query_features, device="cuda"):
    """Load query features from the directory of .npy files specified by query_features."""
    text_feat = np.load(os.path.join(query_features, sentences))
    text_feat = torch.from_numpy(text_feat).to(device)
    if text_feat.ndim == 1:
        text_feat = text_feat.unsqueeze(0)
    if text_feat.ndim != 2 or text_feat.shape[0] != 1:
        raise ValueError(f"Expected a (1, D) query feature: {sentences}")
    if video_features.ndim != 2 or video_features.shape[0] == 0:
        raise ValueError("Localization requires nonempty video frame features of shape (T, D).")
    v1 = F.normalize(text_feat, dim=-1)
    v2 = F.normalize(torch.as_tensor(video_features, device=device, dtype=v1.dtype), dim=-1)
    return torch.einsum('md,nd->mn', v1, v2)


def interval_union(interval1, interval2):
    """Compute the union of two closed intervals."""

    if torch.max(interval1[0], interval2[0]) <= torch.min(interval1[1], interval2[1]):

        start = torch.min(interval1[0], interval2[0])
        end = torch.max(interval1[1], interval2[1])
        return torch.tensor([start, end])
    else:

        return torch.stack([interval1, interval2])

def interval_intersection(interval1, interval2):
    """Compute the intersection of two closed intervals."""
    start = torch.max(interval1[0], interval2[0])
    end = torch.min(interval1[1], interval2[1])

    if start > end:
        return None, 0, 0
    if interval1[0] > interval2[0]:
        flag1 = 2
    else:
        flag1 = 1
    if interval1[0] == interval2[0]:
        flag1 = 0

    if interval1[1] > interval2[1]:
        flag2 = 1
    else:
        flag2 = 2
    if interval1[1] == interval2[1]:
        flag2 = 0
    return torch.tensor([start, end]), flag1, flag2

def create_mask(intervals, length):

    mask = torch.zeros(length, dtype=torch.bool)

    if intervals.numel() == 0:
        return mask

    scaled_intervals = intervals * (length - 1)
    if scaled_intervals.dim() != 2:
        scaled_intervals = scaled_intervals.unsqueeze(0)

    for interval in scaled_intervals:
        start = torch.floor(interval[0])
        end = torch.ceil(interval[1])
        start = int(start.item())
        end = int(end.item())

        start = max(0, min(start, length - 1))
        end = max(0, min(end, length - 1))

        mask[start:end + 1] = True

    return mask

def normalize_by_sum(tensor):

    return tensor/torch.sum(tensor)
