"""Original TAG localization implementation (CUDA), separate from the three-stage pipeline."""
import torch
import numpy as np
from scipy.optimize import minimize_scalar
import torch.nn.functional as F
import os

def gaussian_kernel(size, sigma=1):
    size = int(size) // 2
    x = np.arange(-size, size + 1)
    normal = 1 / (np.sqrt(2.0 * np.pi) * sigma)
    g = np.exp(-x ** 2 / (2.0 * sigma ** 2)) * normal
    return g

def exceeds_dynamic_threshold(f, f1, f2, ths):
    return (((3 * f) > ths) | ((2 * f + f1) > ths) | ((f + f1 + f2) > ths))

def get_dynamic_scores(scores, stride, masks, ths=0.0005, sigma=1):
    gstride = min(stride - 2, 3)
    if (stride < 3):
        gkernel = torch.ones((1, 1, 1)).to('cuda')
    else:
        gkernel = gaussian_kernel(gstride, sigma)
        gkernel = torch.from_numpy(gkernel).float().to('cuda')
        gkernel = gkernel.view(1, 1, -1)
    gscore = F.conv1d(scores.view(-1, 1, scores.size(-1)), gkernel).view(scores.size(0), -1)

    diffres = torch.diff(gscore).to('cuda')
    pad_left = torch.zeros((diffres.size(0), (masks.size(-1) - diffres.size(-1)) // 2)).to('cuda')
    pad_right = torch.zeros((diffres.size(0), masks.size(-1) - diffres.size(-1) - pad_left.size(-1))).to('cuda')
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

    dynamic_idxs = torch.from_numpy(dynamic_idxs).to('cuda')
    dynamic_scores = torch.from_numpy(dynamic_scores).to('cuda')
    return dynamic_idxs, dynamic_scores

def extract_static_score(start, end, cum_scores, num_frames, scores):
    kernel_size = end - start
    if end - 1 >= cum_scores.shape[0]:
        end = cum_scores.shape[0]

    if start == 0:
        inner_sum = cum_scores[end - 1]
    else:

        inner_sum = cum_scores[end - 1] - cum_scores[start - 1]

    outer_sum = cum_scores[num_frames - 1] - inner_sum

    if kernel_size != num_frames:
        static_score = inner_sum / kernel_size - outer_sum / (num_frames - kernel_size)
    else:

        static_score = inner_sum / kernel_size
    return static_score

def scores_masking(scores, masks):

    if scores.shape[1] < 3:
        masks = masks.squeeze()
    else:

        padded_masks = F.pad(masks, (1, 1), mode='constant', value=False)

        final_masks = padded_masks.clone()
        for i in range(2, padded_masks.shape[1] - 1):
            window = padded_masks[:, i - 1: i + 2]
            if window.sum() < 2:
                final_masks[:, i] = 0

        masks = final_masks[:, 1:-1].squeeze()

    if not masks.any():
        masks[:] = True

    masked_indices = torch.nonzero(masks, as_tuple=True)[0]

    return masks, masked_indices

def alignment_adjustment(data, scale_gamma, device, lambda_max=2, lambda_min=-2):

    epsilon = 1e-6
    data = data + abs(data.min()) + epsilon if np.any(data <= 0) else data

    def boxcox_transformed(x, lmbda):
        if lmbda == 0:
            return np.log(x)
        else:
            return (x ** lmbda - 1) / lmbda
        return x

    def neg_log_likelihood(lmbda):
        transformed_data = boxcox_transformed(data, lmbda)

        var = np.var(transformed_data, ddof=1)
        return -np.sum(np.log(np.abs(transformed_data))) + 0.5 * len(data) * np.log(var)

    result = minimize_scalar(neg_log_likelihood, bounds=(lambda_min, lambda_max), method='bounded')
    best_lambda = result.x

    transformed_data = boxcox_transformed(data, best_lambda)

    original_min, original_max = data.min(), data.max()
    transformed_min, transformed_max = transformed_data.min(), transformed_data.max()
    transformed_data = (transformed_data - transformed_min) / (transformed_max - transformed_min)
    is_scale = False
    if original_max - original_min > scale_gamma:
        is_scale = True
        transformed_data = transformed_data * (original_max - original_min) + original_min
    else:
        transformed_data = transformed_data * (scale_gamma) + original_min

    normalized_scores = torch.tensor(transformed_data, device=device).unsqueeze(0)

    return normalized_scores, is_scale

def temporal_aware_feature_smoothing(kernel_size, features):
    padding_size = kernel_size // 2
    padded_features = torch.cat((features[0].repeat(padding_size, 1), features, features[-1].repeat(padding_size, 1)),
                                dim=0)
    kernel = torch.ones(padded_features.shape[1], 1, kernel_size).cuda() / kernel_size
    padded_features = padded_features.unsqueeze(0).permute(0, 2, 1)
    padded_features = padded_features.float()

    temporal_aware_features = F.conv1d(padded_features, kernel, padding=0, groups=padded_features.shape[1])
    temporal_aware_features = temporal_aware_features.permute(0, 2, 1)
    temporal_aware_features = temporal_aware_features[0]

    return temporal_aware_features

def tckmeans_clustering_gpu(k, features, temporal_window=7, n_iter=100, tol=1e-4):
    torch.manual_seed(60)
    features = features.cuda()
    n_samples, n_features = features.shape
    half_window = temporal_window // 2

    centroids = torch.empty((k, n_features), device=features.device)
    random_idx = torch.randint(0, n_samples, (1,))
    centroids[0] = features[random_idx]
    for i in range(1, k):
        dists = torch.min(torch.cdist(features, centroids[:i]) ** 2, dim=1).values
        probs = dists / dists.sum()
        cum_probs = torch.cumsum(probs, dim=0)
        r = torch.rand(1, device=features.device)
        next_idx = torch.searchsorted(cum_probs, r).item()
        centroids[i] = features[next_idx]

    labels = torch.zeros(n_samples, dtype=torch.long, device=features.device)

    for _ in range(n_iter):
        base_distances = torch.cdist(features, centroids, p=2)
        new_labels = torch.empty_like(labels)

        for i in range(n_samples):
            start = max(0, i - half_window)
            end = min(n_samples, i + half_window + 1)

            spatial_costs = base_distances[start:end].mean(dim=0)
            new_labels[i] = torch.argmin(spatial_costs)

        new_centroids = torch.stack([
            features[new_labels == j].mean(dim=0) if (new_labels == j).sum() > 0 else centroids[j]
            for j in range(k)
        ])

        if torch.allclose(centroids, new_centroids, atol=tol):
            break

        centroids = new_centroids
        labels = new_labels

    return labels.cpu()

def kmeans_clustering_gpu(k, features, n_iter=100, tol=1e-4):

    torch.manual_seed(60)
    features = features.cuda()
    n_samples, n_features = features.shape

    centroids = torch.empty((k, n_features), device=features.device)

    random_idx = torch.randint(0, n_samples, (1,))
    centroids[0] = features[random_idx]

    for i in range(1, k):

        distances = torch.min(torch.cdist(features, centroids[:i]) ** 2, dim=1).values
        probabilities = distances / distances.sum()
        cumulative_probs = torch.cumsum(probabilities, dim=0)
        random_value = torch.rand(1, device=features.device)
        next_idx = torch.searchsorted(cumulative_probs, random_value).item()
        centroids[i] = features[next_idx]

    for i in range(n_iter):

        distances = torch.cdist(features, centroids, p=2)

        labels = torch.argmin(distances, dim=1)

        new_centroids = torch.stack(
            [features[labels == j].mean(dim=0) if (labels == j).sum() > 0 else centroids[j] for j in range(k)])

        if torch.allclose(centroids, new_centroids, atol=tol):
            break

        centroids = new_centroids

    return labels.cpu()

def kmeans_clustering_legacy_gpu(k, features, n_iter=100, tol=1e-4):

    torch.manual_seed(60)
    features = features.cuda()
    n_samples, n_features = features.shape

    random_indices = torch.randperm(n_samples)[:k]
    centroids = features[random_indices].clone()

    for i in range(n_iter):

        distances = torch.cdist(features, centroids, p=2)

        labels = torch.argmin(distances, dim=1)

        new_centroids = torch.stack([
            features[labels == j].mean(dim=0) if (labels == j).sum() > 0 else centroids[j]
            for j in range(k)
        ])

        if torch.allclose(centroids, new_centroids, atol=tol):
            break

        centroids = new_centroids

    return labels.cpu()

def segment_scenes_by_cluster(cluster_labels):
    scene_segments = []
    start_idx = 0

    current_label = cluster_labels[0]
    for i in range(1, len(cluster_labels)):
        if cluster_labels[i] != current_label:
            scene_segments.append([start_idx, i])
            start_idx = i
            current_label = cluster_labels[i]

    scene_segments.append([start_idx, len(cluster_labels)])
    scene_segments.append([len(cluster_labels), len(cluster_labels)])

    return scene_segments

def get_proposals_with_scores(scene_segments, cum_scores, frame_scores, num_frames, prior):
    proposals = []
    proposals_static_scores = []
    for i in range(len(scene_segments)):
        for j in range(i + 1, len(scene_segments)):
            start = scene_segments[i][0]
            last = scene_segments[j][0]
            if (last - start) > num_frames * prior:
                continue
            score_static = extract_static_score(start, last, cum_scores, len(cum_scores), frame_scores).item()

            proposals.append([start, last])
            proposals_static_scores.append(round(score_static, 4))

    return proposals, proposals_static_scores

def generate_tag_proposals(video_features, sentences, stride, tckmeans, q_id, *, query_features):
    num_frames = video_features.shape[0]

    with torch.no_grad():

        text_feat = np.load(os.path.join(query_features, q_id))
        text_feat = torch.from_numpy(text_feat).to('cuda')

    v1 = F.normalize(text_feat, dim=-1)
    v2 = F.normalize(torch.tensor(video_features, device='cuda', dtype=v1.dtype), dim=-1)
    scores = torch.einsum('md,npd->mnp', v1, v2)
    scores, scores_idx = scores.max(dim=-1)
    scores = scores.mean(dim=0, keepdim=True)

    initial_masks = scores > 0.2
    masks, masked_indices = scores_masking(scores, initial_masks)

    data = scores[:, masks].flatten().cpu().numpy()
    normalized_scores, is_scale = alignment_adjustment(data, 0.8, scores.device, lambda_max=2,
                                                       lambda_min=-2)

    video_features = torch.tensor(video_features).cuda()
    scores_idx = scores_idx.reshape(-1)
    selected_video_features = video_features[torch.arange(num_frames), scores_idx]

    time_features = (torch.arange(num_frames) / num_frames).unsqueeze(1).cuda()
    selected_video_time_features = torch.cat((selected_video_features, time_features), dim=1)
    selected_video_time_features = selected_video_time_features[masks]

    temporal_aware_features = temporal_aware_feature_smoothing(21,
                                                               selected_video_time_features)

    kmeans_k = min(9, max(2, len(masked_indices)))
    kmeans_labels = kmeans_clustering_gpu(kmeans_k, temporal_aware_features)

    scene_segments = segment_scenes_by_cluster(kmeans_labels)

    cum_scores = torch.cumsum(normalized_scores, dim=1)[0]
    final_proposals, final_proposals_static_score = get_proposals_with_scores(scene_segments, cum_scores,
                                                                              normalized_scores, num_frames,
                                                                              1)

    final_proposals = [
        [
            masked_indices[start].item() if start < len(masked_indices) else num_frames,
            masked_indices[last].item() if last < len(masked_indices) else num_frames
        ]
        for start, last in final_proposals
    ]

    if len(final_proposals) == 0:
        final_proposals.append([0, num_frames])
        final_proposals_static_score.append(1)

    final_proposals = torch.tensor(final_proposals)
    final_proposals_static_score = torch.tensor(final_proposals_static_score)
    _, index_static = final_proposals_static_score.sort(descending=True)
    final_proposals = final_proposals[index_static]
    final_proposals_scores = final_proposals_static_score[index_static]

    masked_scores = scores * initial_masks.float()
    stride = min(stride, masked_scores.size(-1) // 2)

    dynamic_idxs, dynamic_scores = get_dynamic_scores(masked_scores, stride, initial_masks.float())
    dynamic_frames = torch.round(dynamic_idxs * num_frames).int()

    for final_proposal in final_proposals:
        current_frame = final_proposal[0]
        dynamic_prefix = dynamic_frames[0][current_frame]
        while True:
            if current_frame == 0 or dynamic_frames[0][current_frame - 1] != dynamic_prefix:
                break
            current_frame -= 1
        final_proposal[0] = current_frame

    final_prefix = final_proposals[:, 0].clone().detach()

    return [final_proposals], [final_proposals_scores], [final_prefix], num_frames

def localize_tag(video_feature, duration, query_json, stride, tckmeans=False, q_id=None, *, query_features):
    answer = []
    for query in query_json:

        proposals, scores, pre_proposals, num_frames = generate_tag_proposals(video_feature, "ok", stride, tckmeans, q_id, query_features=query_features)

        if len(proposals[0]) == 0:
            static_pred = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
            dynamic_pred = np.array([0.0, 0.0, 0.0])
            scores = np.array([1.0, 1.0, 1.0])
        else:
            static_pred = proposals[0] / num_frames * duration
            dynamic_pred = pre_proposals[0] / num_frames * duration
            scores = scores[0]
            scores = scores / scores.max()

        query['response'] = []
        for i in range(len(static_pred)):
            query['response'].append({
                'start': float(dynamic_pred[i]),
                'static_start': float(static_pred[i][0]),
                'end': float(static_pred[i][1]),
                'confidence': float(scores[i])
            })
        answer.append(query)

    proposals = []
    for t in range(17):
        proposals += [[p['response'][t]['static_start'], p['response'][t]['end'], p['response'][t]['confidence']] for p
                      in answer if len(p['response']) > t]

    return proposals
