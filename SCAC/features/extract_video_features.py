"""Extract per-frame BLIP or BLIP-2 video features into .npy files."""

import argparse
import math
import random
from pathlib import Path



MODEL_CONFIGS = {
    "blip": ("blip_image_text_matching", "large"),
    "blip2": ("blip2_image_text_matching", "coco"),
}
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v",
    ".mpg", ".mpeg", ".flv", ".wmv", ".ts",
}


def sample_video_frames(fname, fps=3, stride=None, max_duration=None):
    import torch
    from decord import VideoReader, bridge, cpu

    # Decord returns NDArray by default; explicitly switch to torch.Tensor.
    bridge.set_bridge("torch")
    vr = VideoReader(str(fname), num_threads=1, ctx=cpu(0))
    src_fps = float(vr.get_avg_fps())
    if len(vr) == 0 or not math.isfinite(src_fps) or src_fps <= 0:
        raise ValueError(f"Empty video or invalid frame rate: {fname}")

    # An explicit frame stride takes precedence over the target sampling FPS.
    if stride is None:
        target_fps = 1 if fps is None else fps
        stride = max(1, int(round(src_fps / target_fps)))

    max_frames = None
    if max_duration is not None:
        max_frames = max(1, int(round(max_duration * src_fps)))

    frames = []
    for index, frame in enumerate(vr):
        if max_frames is not None and index >= max_frames:
            break
        if index % stride == 0:
            frames.append(frame)

    if not frames:
        raise ValueError(f"No video frames were sampled: {fname}")

    return torch.stack(frames, dim=0).permute(0, 3, 1, 2).float() / 255.0


def extract_visual_features(
    video_path,
    model,
    vis_processor,
    model_name="blip",
    device="cuda:0",
    fps=3,
    stride=None,
    max_duration=None,
    batch_size=128,
):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        video = sample_video_frames(
            video_path, fps=fps, stride=stride, max_duration=max_duration
        )
        images = vis_processor(video)
        features = []

        for start in range(0, images.size(0), batch_size):
            batch_img = images[start:start + batch_size].to(device)

            if model_name == "blip":
                # Preserve the original BLIP path: CLS token -> projection -> L2 normalization.
                image_embeds = model.visual_encoder.forward_features(batch_img)
                image_feats = F.normalize(
                    model.vision_proj(image_embeds[:, 0, :]), dim=-1
                )
            elif model_name == "blip2":
                # Preserve the original BLIP-2 path: visual encoder -> Q-Former -> projection.
                with model.maybe_autocast():
                    image_embeds = model.ln_vision(model.visual_encoder(batch_img))

                image_embeds = image_embeds.float()
                image_atts = torch.ones(
                    image_embeds.size()[:-1], dtype=torch.long, device=device
                )
                query_tokens = model.query_tokens.expand(
                    image_embeds.shape[0], -1, -1
                )
                query_output = model.Qformer.bert(
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
                # Keep the original BLIP-2 projection without additional normalization.
                image_feats = model.vision_proj(query_output.last_hidden_state)
            else:
                raise ValueError(f"Unsupported model: {model_name}")

            features.append(image_feats.cpu().half())

        # BLIP: [sampled frames, feature dimension]; BLIP-2 adds a query dimension.
        return torch.cat(features, dim=0).numpy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract BLIP / BLIP-2 video features"
    )
    parser.add_argument(
        "--model", type=str.lower, choices=MODEL_CONFIGS, default="blip",
        help="Feature model; defaults to blip, or use --model blip2",
    )
    parser.add_argument(
        "--input_root", type=str,
        required=True,
    )
    parser.add_argument(
        "--save_root", type=str, required=True,
        help="Output directory for video NPY features",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    import numpy as np
    from lavis.models import load_model_and_preprocess
    from torchvision import transforms
    from tqdm import tqdm

    input_root = Path(args.input_root)
    save_root = Path(args.save_root)
    if not input_root.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {input_root}")

    videos = [
        path for path in input_root.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not videos:
        print(f"No video files found: {input_root}")
        return
    save_root.mkdir(parents=True, exist_ok=True)
    random.shuffle(videos)

    model_id, model_type = MODEL_CONFIGS[args.model]
    model, vis_processors, _ = load_model_and_preprocess(
        model_id, model_type, device="cuda:0", is_eval=True
    )
    vis_processor = transforms.Compose([
        transform for transform in vis_processors["eval"].transform.transforms
        if not isinstance(transform, transforms.ToTensor)
    ])

    print(f"Model: {args.model}; input: {input_root}; output: {save_root}")
    for video_path in tqdm(videos, desc=f"Extracting {args.model}"):
        save_path = save_root / f"{video_path.stem}.npy"
        if save_path.exists():
            continue

        features = extract_visual_features(
            video_path,
            model=model,
            vis_processor=vis_processor,
            model_name=args.model,
            device="cuda:0",
            fps=3,
            stride=None,
            max_duration=None,
            batch_size=128 if args.model == "blip" else 256,
        )
        np.save(save_path, features)


if __name__ == "__main__":
    main()
