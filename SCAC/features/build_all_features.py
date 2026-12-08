import ast
import json
import math
from pathlib import Path
import re
import sys


QUERY_PROMPT = """As a language model, your task is to process a user-provided text query describing video content. Follow these steps carefully to analyze and restructure the query:
1. Query Rewriting: First, rewrite the original user query into multiple versions. Ensure that the rewritten queries are diverse in sentence structure, word choice, and expression while preserving the original meaning. Avoid introducing any additional semantics or conflicting information beyond what is present in the original query.
2. Query Decomposition: Analyze the rewritten queries and break them down into multiple distinct atomic queries. Each atomic query should represent a single, simple action or piece of information from the video content. Ensure that each atomic query is unique and does not duplicate content or meaning with another atomic query.
3. Temporal Analysis and Ordering: Examine the atomic queries to infer the likely sequence of events or actions in the video based on the described content. Sort the atomic queries into a chronologically ordered list.

Additional Guidelines:
1. Ensure that rewritten queries remain faithful to the original query’s information and do not introduce extraneous details or contradictions.
2. Each atomic query must be concise and focused on a single action or detail.
3. Maintain uniqueness among atomic queries to avoid redundancy.

Output Format:
our response must strictly adhere to the following format, output only one query list at a time, as shown in the example below. Do not include any additional information, explanations, or context beyond the structured output. Do not use json format.

Example Input Query: "A man wearing a chef’s hat is seen speaking to the camera and leads into a completed cake made and various ingredients being poured into a bowl."

Example Output:
["A man is wearing a chef’s hat.", "The man speaks to the camera.", "A completed cake is shown.", "Ingredients are poured into a bowl."]
"""


def load_query_annotations(path):
    """Read the original video-to-query mapping from JSON or JSON Lines."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Query annotation file is empty: {path}")

    try:
        documents = [json.loads(text)]
    except json.JSONDecodeError:
        documents = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid query JSON/JSONL at {path}:{line_number}: {exc.msg}"
                ) from exc

    annotations = {}
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Each query JSON object must map video IDs to records")
        for video_id, record in document.items():
            if (
                not isinstance(video_id, str) or not video_id.strip()
                or video_id in {".", ".."}
                or any(character in video_id for character in ("/", "\\", "\x00"))
            ):
                raise ValueError(f"Invalid video ID in query annotations: {video_id!r}")
            if video_id in annotations:
                raise ValueError(f"Duplicate video ID in query annotations: {video_id}")
            if not isinstance(record, dict):
                raise ValueError(f"Query record for {video_id!r} must be an object")
            sentences = record.get("sentences")
            if not isinstance(sentences, list) or any(
                not isinstance(sentence, str) or not sentence.strip()
                for sentence in sentences
            ):
                raise ValueError(
                    f"sentences for {video_id!r} must be a list of nonempty strings"
                )
            annotations[video_id] = record
    return annotations


def parse_query_event_chain(text):
    """Accept a JSON/Python string list, with optional whole-output code fences."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The query generator returned an empty or non-text response")
    text = text.strip()
    if text.startswith("```"):
        fenced = re.fullmatch(
            r"```(?:json|python|py)?[ \t]*\r?\n(.*?)\r?\n?```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fenced is None:
            raise ValueError("Malformed or unsupported whole-output code fence")
        text = fenced.group(1).strip()

    try:
        chain = json.loads(text)
    except json.JSONDecodeError:
        try:
            # This also supports the original prompt's Python-list format and trailing commas.
            chain = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
            raise ValueError("Expected one list of strings from the query generator") from exc

    if not isinstance(chain, list) or not chain or any(
        not isinstance(event, str) or not event.strip() for event in chain
    ):
        raise ValueError("The query chain must be a nonempty, flat list of nonempty strings")
    return chain


class QueryEventChainGenerator:
    """Query Event Chain Generation (SCAC Section III-B) using the original prompt."""

    def __init__(
        self,
        url="http://localhost:11434/api/generate",
        model="llama3.1:8b-instruct-fp16",
        temperature=0.7,
        max_tokens=256,
        retries=5,
        timeout=300,
        keep_alive="5m",
    ):
        if not isinstance(retries, int) or retries < 1:
            raise ValueError("retries must be a positive integer")
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite, nonnegative number")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        self.url = url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.timeout = timeout
        self.keep_alive = keep_alive

    def _post_json(self, payload):
        # Import only when a request is made, keeping --help usable without requests.
        import requests

        response = requests.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Ollama returned a response that is not an object")
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        return data

    def generate_query_event_chain(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The input query must be a nonempty string")
        payload = {
            "model": self.model,
            "prompt": QUERY_PROMPT + "User Input: " + json.dumps(query, ensure_ascii=False),
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        last_error = None
        for attempt in range(1, self.retries + 1):
            try:
                data = self._post_json(payload)
                return parse_query_event_chain(data.get("response"))
            except ImportError as exc:
                raise RuntimeError("Ollama generation requires the requests package") from exc
            except Exception as exc:
                last_error = exc
                if attempt < self.retries:
                    print(
                        f"[query retry {attempt}/{self.retries}] {exc}",
                        file=sys.stderr,
                    )
        raise RuntimeError(
            f"Failed to generate a valid query chain after {self.retries} attempts: {last_error}"
        ) from last_error

    def unload(self):
        """Release the Ollama model after query generation; failures are nonfatal."""
        try:
            self._post_json({"model": self.model, "keep_alive": 0, "stream": False})
            return True
        except Exception as exc:
            print(f"[warning] Could not unload Ollama model {self.model!r}: {exc}", file=sys.stderr)
            return False


class FeatureRuntime:
    """Lazy model runtime; sampled images and captions remain in memory."""

    def __init__(
        self,
        model_name="blip",
        device="cuda:0",
        caption_model_path="models/blip-image-captioning-large",
        caption_device=None,
        vision_batch_size=128,
        text_batch_size=64,
        caption_batch_size=1,
        caption_prompt="",
        caption_jpeg_quality=95,
    ):
        if model_name not in ("blip", "blip2"):
            raise ValueError(f"Unsupported feature model: {model_name}")
        for name, value in (
            ("vision_batch_size", vision_batch_size),
            ("text_batch_size", text_batch_size),
            ("caption_batch_size", caption_batch_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if caption_jpeg_quality is not None and not 1 <= caption_jpeg_quality <= 100:
            raise ValueError("caption_jpeg_quality must be 1..100 or None")

        self.model_name = model_name
        self.device = str(device)
        self.caption_device = str(caption_device if caption_device is not None else device)
        self.caption_model_path = str(caption_model_path)
        self.vision_batch_size = vision_batch_size
        self.text_batch_size = text_batch_size
        self.caption_batch_size = caption_batch_size
        self.caption_prompt = caption_prompt
        self.caption_jpeg_quality = caption_jpeg_quality
        self._feature_model = None
        self._visual_processor = None
        self._caption_model = None
        self._caption_processor = None

    @staticmethod
    def _validate_device(torch, device):
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable for {device}; select a CPU device explicitly")

    def _load_feature_model(self):
        if self._feature_model is not None:
            return
        import torch
        from lavis.models import load_model_and_preprocess
        from torchvision import transforms

        self._validate_device(torch, self.device)
        model_id, model_type = {
            "blip": ("blip_image_text_matching", "large"),
            "blip2": ("blip2_image_text_matching", "coco"),
        }[self.model_name]
        model, vis_processors, _ = load_model_and_preprocess(
            model_id, model_type, device=self.device, is_eval=True
        )
        processor = transforms.Compose([
            transform for transform in vis_processors["eval"].transform.transforms
            if not isinstance(transform, transforms.ToTensor)
        ])
        self._feature_model = model
        self._visual_processor = processor

    def _load_caption_model(self):
        if self._caption_model is not None:
            return
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._validate_device(torch, self.caption_device)
        processor = BlipProcessor.from_pretrained(self.caption_model_path)
        model = BlipForConditionalGeneration.from_pretrained(self.caption_model_path)
        model = model.to(self.caption_device)
        model.eval()
        self._caption_processor = processor
        self._caption_model = model

    def encode_texts(self, texts):
        """Return one float32 feature per text, in input order: [N, D]."""
        import numpy as np
        import torch
        import torch.nn.functional as F

        if isinstance(texts, str):
            raise TypeError("encode_texts expects a sequence of strings, not one string")
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string")
        self._load_feature_model()
        model = self._feature_model
        if not texts:
            return np.empty((0, model.text_proj.out_features), dtype=np.float32)

        features = []
        with torch.no_grad():
            for start in range(0, len(texts), self.text_batch_size):
                batch = texts[start:start + self.text_batch_size]
                if self.model_name == "blip":
                    tokens = model.tokenizer(
                        batch, padding="longest", truncation=True,
                        max_length=model.max_txt_len, return_tensors="pt",
                    ).to(self.device)
                    output = model.text_encoder(
                        tokens.input_ids, attention_mask=tokens.attention_mask,
                        return_dict=True, mode="text",
                    )
                    feature = F.normalize(
                        model.text_proj(output.last_hidden_state[:, 0, :]), dim=-1
                    )
                else:
                    tokens = model.tokenizer(
                        batch, padding="max_length", truncation=True,
                        max_length=35, return_tensors="pt",
                    ).to(self.device)
                    output = model.Qformer.bert(
                        tokens.input_ids, attention_mask=tokens.attention_mask,
                        return_dict=True,
                    )
                    # Preserve the supplied BLIP-2 text-encoding behavior.
                    feature = model.text_proj(output.last_hidden_state[:, 0, :])
                array = feature.detach().float().cpu().numpy()
                if array.ndim != 2 or array.shape[0] != len(batch):
                    raise RuntimeError("Text features do not match the input texts")
                features.append(array)
        return np.concatenate(features, axis=0).astype(np.float32, copy=False)

    def _iter_frame_batches(self, video_path, fps, stride, max_duration):
        import math
        from decord import VideoReader, bridge, cpu

        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive and finite")
        if stride is not None and (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
        ):
            raise ValueError("stride must be a positive integer")
        if max_duration is not None and (
            not math.isfinite(max_duration) or max_duration <= 0
        ):
            raise ValueError("max_duration must be positive and finite")

        # Use native arrays explicitly; the prior scripts changed this global bridge.
        bridge.set_bridge("native")
        reader = VideoReader(str(video_path), num_threads=1, ctx=cpu(0))
        source_fps = float(reader.get_avg_fps())
        frame_count = len(reader)
        if frame_count == 0 or not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Empty video or invalid frame rate: {video_path}")
        if stride is None:
            stride = max(1, int(round(source_fps / (1 if fps is None else fps))))
        if max_duration is not None:
            frame_count = min(frame_count, max(1, int(round(max_duration * source_fps))))

        indices = range(0, frame_count, stride)
        for start in range(0, len(indices), self.vision_batch_size):
            selected = list(indices[start:start + self.vision_batch_size])
            frames = reader.get_batch(selected).asnumpy()
            if frames.ndim != 4 or frames.shape[0] != len(selected) or frames.shape[-1] != 3:
                raise RuntimeError(f"Unexpected decoded frame batch for {video_path}")
            yield frames

    def _encode_images(self, frames):
        import torch
        import torch.nn.functional as F

        self._load_feature_model()
        model = self._feature_model
        with torch.no_grad():
            images = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
            images = self._visual_processor(images).to(self.device)
            if self.model_name == "blip":
                image_embeds = model.visual_encoder.forward_features(images)
                image_features = F.normalize(
                    model.vision_proj(image_embeds[:, 0, :]), dim=-1
                )
            else:
                with model.maybe_autocast():
                    image_embeds = model.ln_vision(model.visual_encoder(images))
                image_embeds = image_embeds.float()
                image_atts = torch.ones(
                    image_embeds.size()[:-1], dtype=torch.long, device=self.device
                )
                query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
                query_output = model.Qformer.bert(
                    query_embeds=query_tokens, encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts, return_dict=True,
                )
                # Preserve all queries and the original unnormalized projection.
                image_features = model.vision_proj(query_output.last_hidden_state)
            return image_features.detach().cpu().half().numpy()

    def _caption_frames(self, frames):
        from io import BytesIO
        from PIL import Image
        import torch

        self._load_caption_model()
        captions = []
        with torch.no_grad():
            for start in range(0, len(frames), self.caption_batch_size):
                images = []
                try:
                    for frame in frames[start:start + self.caption_batch_size]:
                        raw_image = Image.fromarray(frame)
                        if self.caption_jpeg_quality is None:
                            images.append(raw_image)
                        else:
                            # Simulate the old JPEG save/read step without writing a file.
                            try:
                                with BytesIO() as buffer:
                                    raw_image.save(buffer, format="JPEG", quality=self.caption_jpeg_quality)
                                    buffer.seek(0)
                                    with Image.open(buffer) as decoded:
                                        images.append(decoded.convert("RGB"))
                            finally:
                                raw_image.close()
                    kwargs = {"images": images, "return_tensors": "pt"}
                    if self.caption_prompt:
                        kwargs["text"] = [self.caption_prompt] * len(images)
                    inputs = self._caption_processor(**kwargs).to(self.caption_device)
                    generated = self._caption_model.generate(**inputs)
                    batch_captions = self._caption_processor.batch_decode(
                        generated, skip_special_tokens=True
                    )
                    if len(batch_captions) != len(images) or any(
                        not isinstance(caption, str) or not caption.strip()
                        for caption in batch_captions
                    ):
                        raise RuntimeError("Caption generation returned missing or empty captions")
                    captions.extend(batch_captions)
                finally:
                    for image in images:
                        image.close()
        return captions

    def process_video(self, video_path, fps=3, stride=None, max_duration=None):
        """Return aligned sampled visual features and per-frame captions; no image writes."""
        import numpy as np

        all_features = []
        all_captions = []
        for frames in self._iter_frame_batches(video_path, fps, stride, max_duration):
            features = self._encode_images(frames)
            captions = self._caption_frames(frames)
            expected_ndim = 2 if self.model_name == "blip" else 3
            if (
                features.ndim != expected_ndim or features.shape[0] != len(frames)
                or len(captions) != len(frames)
            ):
                raise RuntimeError(f"Frame, feature, and caption counts differ for {video_path}")
            all_features.append(features)
            all_captions.extend(captions)
        if not all_features:
            raise ValueError(f"No sampled frames from {video_path}")
        features = np.concatenate(all_features, axis=0).astype(np.float16, copy=False)
        return features, all_captions


import argparse
import importlib.util
import os
import tempfile


VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v",
    ".mpg", ".mpeg", ".flv", ".wmv", ".ts",
}


def list_input_videos(root):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {root}")
    videos = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: p.name,
    )
    seen = set()
    for video in videos:
        if video.stem in seen:
            raise ValueError(f"Videos share the same output ID: {video.stem}")
        seen.add(video.stem)
    if not videos:
        raise ValueError(f"No supported video files in: {root}")
    return videos


def group_video_events(captions):
    """Group video events (SCAC Section III-C), preserving first-occurrence order and case-insensitive exact deduplication."""
    groups = []
    seen = {}
    for frame_row, caption in enumerate(captions):
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing caption for sampled frame {frame_row}")
        key = caption.lower()
        if key not in seen:
            seen[key] = len(groups)
            groups.append((caption, []))
        groups[seen[key]][1].append(frame_row)
    return groups


def save_npy_atomic(path, array):
    """Commit a final numeric .npy; incomplete writes never replace a final file."""
    import numpy as np

    path = Path(path)
    array = np.asarray(array)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Refusing invalid numeric features for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def prune_previous_features(directory, pattern, keep_names):
    """Remove only obsolete final features for the video ID just regenerated."""
    for path in Path(directory).iterdir():
        if path.is_file() and pattern.fullmatch(path.name) and path.name not in keep_names:
            path.unlink()


def save_query_annotations(path, annotations, jsonl=True):
    """Save final metadata with the exact events used for the query features."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.stem}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            if jsonl:
                for video_id, record in annotations.items():
                    handle.write(json.dumps({video_id: record}, ensure_ascii=False) + "\n")
            else:
                json.dump(annotations, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def get_existing_query_event_chain(record, index):
    """Reuse a validated decomposition when it is present in the input."""
    responses = record.get("response")
    if responses is None:
        return None
    if not isinstance(responses, list) or len(responses) != len(record["sentences"]):
        raise ValueError("response must have one entry per original sentence")
    chain = responses[index]
    if chain is None or chain == {} or chain == []:
        return None
    return parse_query_event_chain(json.dumps(chain, ensure_ascii=False))


def save_query_and_event_chain_features(video_id, records, runtime, output_dir):
    import numpy as np

    texts = []
    layout = []
    for query_index, sentence, events in records:
        layout.append((query_index, len(texts), len(events)))
        texts.extend([sentence, *events])
    if texts:
        features = np.asarray(runtime.encode_texts(texts), dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != len(texts):
            raise ValueError(f"Query/text feature count mismatch: {video_id}")
    keep_names = set()
    event_count = 0
    for query_index, offset, count in layout:
        sentence_name = f"{video_id}_s_{query_index}.npy"
        save_npy_atomic(output_dir / sentence_name, features[offset:offset + 1])
        keep_names.add(sentence_name)
        for event_index in range(count):
            name = f"{video_id}_{query_index}_{event_index}.npy"
            row = offset + 1 + event_index
            save_npy_atomic(output_dir / name, features[row:row + 1])
            keep_names.add(name)
            event_count += 1
    pattern = re.compile(rf"{re.escape(video_id)}_(?:s_\d+|\d+_\d+)\.npy")
    prune_previous_features(output_dir, pattern, keep_names)
    return event_count


def save_video_and_event_chain_features(video_id, visual_features, captions, runtime, video_dir, event_dir):
    import numpy as np

    visual_features = np.asarray(visual_features, dtype=np.float16)
    if visual_features.ndim not in (2, 3) or visual_features.shape[0] == 0:
        raise ValueError(f"Invalid video feature shape for {video_id}: {visual_features.shape}")
    frame_count = visual_features.shape[0]
    if len(captions) != frame_count:
        raise ValueError(f"Caption/frame count mismatch: {video_id}")
    groups = group_video_events(captions)
    text_features = np.asarray(runtime.encode_texts([text for text, _ in groups]), dtype=np.float32)
    if (
        text_features.ndim != 2 or text_features.shape[0] != len(groups)
        or text_features.shape[-1] != visual_features.shape[-1]
    ):
        raise ValueError(f"Video-event text and visual features are incompatible: {video_id}")

    event_arrays = {}
    for group_index, (_, frame_rows) in enumerate(groups):
        # Preserve get_median's lower-median rule, now over numeric sampled-row indices.
        representative = sorted(frame_rows)[(len(frame_rows) - 1) // 2]
        # Legacy keys are normalized positions, not seconds. This definition satisfies
        # round(position * T) == representative, without the old one-based-index bug.
        position = float(representative / frame_count)
        name = f"{video_id}_{position}.npy"
        visual_rows = np.atleast_2d(visual_features[representative]).astype(np.float32)
        event_arrays[name] = np.vstack((text_features[group_index:group_index + 1], visual_rows))

    save_npy_atomic(video_dir / f"{video_id}.npy", visual_features)
    for name, array in event_arrays.items():
        save_npy_atomic(event_dir / name, array)
    number = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    pattern = re.compile(rf"{re.escape(video_id)}_{number}\.npy")
    prune_previous_features(event_dir, pattern, set(event_arrays))
    return len(groups)


def _progress(items, **kwargs):
    try:
        from tqdm import tqdm
    except ImportError:
        return items
    return tqdm(items, **kwargs)


def _check_dependencies(args):
    names = ["numpy", "torch", "torchvision", "lavis"]
    if args.stage != "query":
        names.extend(["decord", "PIL", "transformers"])
    if args.stage != "video":
        names.append("requests")
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing packages in the current Python environment: " + ", ".join(missing))


def build_all_features(
    args, runtime_factory=None, generator_factory=None, *,
    video_features=None, query_features=None, video_chain_features=None,
):
    annotations = load_query_annotations(args.query_input) if args.stage != "video" else {}
    videos = list_input_videos(args.video_root) if args.stage != "query" else []
    query_count = sum(len(record["sentences"]) for record in annotations.values())
    root = Path(args.output_root)
    video_dir = Path(video_features) if video_features is not None else root / args.dataset
    query_dir = Path(query_features) if query_features is not None else root / f"{args.dataset}_query_chain"
    event_dir = Path(video_chain_features) if video_chain_features is not None else root / f"{args.dataset}_video_chain"
    query_chain_output = Path(args.query_chain_output)
    for video_id, record in annotations.items():
        for index in range(len(record["sentences"])):
            get_existing_query_event_chain(record, index)
    print(f"Inputs: {len(videos)} videos, {query_count} original queries; feature model: {args.model}")
    print(f"Video features: {video_dir}")
    print(f"Query-chain features: {query_dir}")
    print(f"Video-chain features: {event_dir}")
    if args.check_only:
        print("Input check complete. No models were loaded and no outputs were written.")
        return {"input_videos": len(videos), "input_queries": query_count}

    if runtime_factory is None:
        _check_dependencies(args)
        runtime_factory = FeatureRuntime
    if generator_factory is None:
        generator_factory = QueryEventChainGenerator

    # Generate text before loading local GPU models. Reuse supplied decompositions.
    chains_by_video = {video_id: [] for video_id in annotations}
    if query_count:
        needs_generation = any(
            get_existing_query_event_chain(record, index) is None
            for record in annotations.values()
            for index in range(len(record["sentences"]))
        )
        generator = generator_factory(
            url=args.ollama_url, model=args.ollama_model,
            temperature=0.7, max_tokens=256,
            retries=50, timeout=300,
        ) if needs_generation else None
        queries = (
            (video_id, index, sentence)
            for video_id, record in annotations.items()
            for index, sentence in enumerate(record["sentences"])
        )
        try:
            for video_id, index, sentence in _progress(queries, total=query_count, desc="Query chains"):
                try:
                    events = get_existing_query_event_chain(annotations[video_id], index)
                    if events is None:
                        events = generator.generate_query_event_chain(sentence)
                except Exception as exc:
                    raise RuntimeError(f"Query-chain generation failed: {video_id}, query {index}") from exc
                chains_by_video[video_id].append((index, sentence, events))
        finally:
            if generator is not None:
                generator.unload()

    runtime = runtime_factory(
        model_name=args.model, device="cuda:0", caption_model_path=args.caption_model,
        caption_device=None, vision_batch_size=128 if args.model == "blip" else 256,
        text_batch_size=64, caption_batch_size=1,
        caption_prompt="", caption_jpeg_quality=95,
    )
    stats = {"videos": 0, "query_sentences": 0, "query_events": 0, "video_events": 0}
    if args.stage != "video":
        query_dir.mkdir(parents=True, exist_ok=True)
        for video_id in _progress(list(chains_by_video), desc="Query features"):
            records = chains_by_video.pop(video_id)
            stats["query_events"] += save_query_and_event_chain_features(video_id, records, runtime, query_dir)
            stats["query_sentences"] += len(records)
            annotations[video_id] = {
                **annotations[video_id],
                "response": [events for _, _, events in records],
            }
        save_query_annotations(query_chain_output, annotations)
        print(f"Query-chain metadata: {query_chain_output}")

    if args.stage != "query":
        video_dir.mkdir(parents=True, exist_ok=True)
        event_dir.mkdir(parents=True, exist_ok=True)
        for video in _progress(videos, desc="Video and event features"):
            visual_features, captions = runtime.process_video(
                video, fps=3, stride=None, max_duration=None
            )
            event_count = save_video_and_event_chain_features(
                video.stem, visual_features, captions, runtime, video_dir, event_dir
            )
            stats["videos"] += 1
            stats["video_events"] += event_count
            print(f"{video.name}: {visual_features.shape[0]} sampled frames, {event_count} video events")
    return stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate video/query-chain/video-chain NPY features and query-chain metadata.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--query_input", "--input_file", default=None, help="JSON/JSONL annotations; may already contain response")
    parser.add_argument("--video_root", "--input_root", default=None, help="Directory containing the input videos")
    parser.add_argument("--output_root", default=None, help="Default: data/features/<model>")
    parser.add_argument("--query_chain_output", default=None, help="Final JSONL metadata; default: <output_root>/<dataset>_query_chain.jsonl")
    parser.add_argument("--dataset", default="didemo", help="Prefix for the three feature directories")
    parser.add_argument("--model", choices=("blip", "blip2"), default="blip", help="Shared visual/text feature encoder")
    parser.add_argument("--caption_model", default="models/blip-image-captioning-large", help="Local BLIP captioning weights, independent of --model")
    parser.add_argument("--ollama_url", default="http://localhost:11434/api/generate")
    parser.add_argument("--ollama_model", default="llama3.1:8b-instruct-fp16")
    parser.add_argument("--stage", choices=("all", "query", "video"), default="all", help="Default produces all three feature types")
    parser.add_argument("--check_only", action="store_true", help="Validate input layout without inference or output writes")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.dataset):
        parser.error("--dataset must be a simple directory prefix, such as didemo or cha")
    if args.output_root is None:
        args.output_root = f"data/features/{args.model}"
    if args.query_chain_output is None:
        args.query_chain_output = str(Path(args.output_root) / f"{args.dataset}_query_chain.jsonl")
    if args.stage != "video" and args.query_input is None:
        parser.error("--query_input is required for query/all stages")
    if args.stage != "query" and args.video_root is None:
        parser.error("--video_root is required for video/all stages")
    return args


def main():
    args = parse_args()
    stats = build_all_features(args)
    if not args.check_only:
        print("Complete: " + ", ".join(f"{key}={value}" for key, value in stats.items()))


if __name__ == "__main__":
    main()
