"""Query Event Chain Generation (SCAC Section III-B) in the original JSON annotation structure."""

import argparse
from pathlib import Path

try:
    from .build_all_features import (
        QueryEventChainGenerator, get_existing_query_event_chain, load_query_annotations,
        save_query_annotations,
    )
except ImportError:
    from build_all_features import (
        QueryEventChainGenerator, get_existing_query_event_chain, load_query_annotations,
        save_query_annotations,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Decompose queries with Ollama")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse completed chains in output_file")
    parser.add_argument("--ollama_url", default="http://localhost:11434/api/generate")
    parser.add_argument("--ollama_model", "--model_name", default="llama3.1:8b-instruct-fp16")
    return parser.parse_args(argv)


def main(argv=None, *, jsonl=False):
    args = parse_args(argv)
    annotations = load_query_annotations(args.input_file)
    if args.resume and Path(args.output_file).is_file():
        previous = load_query_annotations(args.output_file)
        for video_id, record in annotations.items():
            old = previous.get(video_id)
            if old is not None:
                if old["sentences"] != record["sentences"]:
                    raise ValueError(f"Cannot resume changed sentences: {video_id}")
                if "response" in old:
                    record["response"] = old["response"]

    generator = QueryEventChainGenerator(
        url=args.ollama_url, model=args.ollama_model,
        temperature=0.7, max_tokens=256,
        retries=50, timeout=300,
    )
    for video_id, record in annotations.items():
        responses = []
        for index, sentence in enumerate(record["sentences"]):
            events = get_existing_query_event_chain(record, index)
            if events is None:
                events = generator.generate_query_event_chain(sentence)
            responses.append(events)
        record["response"] = responses
        print(f"{video_id}: {len(responses)} query chains")
        if not jsonl:
            save_query_annotations(args.output_file, annotations, jsonl=False)
    save_query_annotations(args.output_file, annotations, jsonl=jsonl)


if __name__ == "__main__":
    main()
