import argparse
import gc
import json
import logging
from pathlib import Path
import pickle
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parent
PATH_KEYS = (
    "query_chain_json", "query_features", "video_chain_features", "video_features",)


def load_config(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config.get("dataset") not in ("act", "cha", "didemo"):
        raise ValueError("dataset must be act, cha, or didemo")
    paths = config.get("paths", {})
    for key in (*PATH_KEYS, *(key for key in ("query_input", "video_root") if key in paths)):
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing configured path: paths.{key}")
        path = Path(value).expanduser()
        paths[key] = str(path if path.is_absolute() else PROJECT_ROOT / path)
    config["paths"] = paths
    models = config.setdefault("models", {})
    if not isinstance(models, dict):
        raise ValueError("models must be a model configuration object")
    models.setdefault("feature_encoder", "blip")
    if models["feature_encoder"] not in ("blip", "blip2"):
        raise ValueError("models.feature_encoder must be blip or blip2")
    if "caption_model" in models:
        if not isinstance(models["caption_model"], str) or not models["caption_model"].strip():
            raise ValueError("models.caption_model must be a local model path")
        path = Path(models["caption_model"]).expanduser()
        models["caption_model"] = str(path if path.is_absolute() else PROJECT_ROOT / path)
    return config


def _validate_paths(paths, directories=(), files=()):
    for key in directories:
        if not Path(paths[key]).is_dir():
            raise FileNotFoundError(f"Missing {key} directory: {paths[key]}")
    for key in files:
        if not Path(paths[key]).is_file():
            raise FileNotFoundError(f"Missing {key} file: {paths[key]}")


def _write_pickle(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_top_candidates(path):
    with Path(path).open("rb") as stream:
        saved = pickle.load(stream)
    if not isinstance(saved, list) or len(saved) != 7 or "similarity_scores_all" not in saved[6]:
        raise ValueError("Invalid retrieval PKL: expected the original seven-element list")
    rankings = saved[6]["similarity_scores_all"]
    if not isinstance(rankings, dict) or not rankings:
        raise ValueError("similarity_scores_all in the retrieval PKL is empty or invalid")
    return {query_id: candidates[:200] for query_id, candidates in rankings.items()}


def prepare_features(config):
    paths = config["paths"]
    models = config["models"]
    for key in ("query_input", "video_root"):
        if key not in paths:
            raise ValueError(f"Feature construction requires paths.{key}")
    for key in ("caption_model", "ollama_model"):
        if not isinstance(models.get(key), str) or not models[key].strip():
            raise ValueError(f"Feature construction requires models.{key}")
    _validate_paths(paths, directories=("video_root",), files=("query_input",))
    from features.build_all_features import build_all_features

    print("[1/4] Building video, query-chain, and video-chain features")
    stats = build_all_features(
        SimpleNamespace(
            query_input=paths["query_input"], video_root=paths["video_root"],
            output_root=str(Path(paths["video_features"]).parent),
            query_chain_output=paths["query_chain_json"], dataset=config["dataset"],
            model=models["feature_encoder"], caption_model=models["caption_model"],
            ollama_model=models["ollama_model"], ollama_url="http://localhost:11434/api/generate",
            stage="all", check_only=False,
        ),
        video_features=paths["video_features"], query_features=paths["query_features"],
        video_chain_features=paths["video_chain_features"],
    )

    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _validate_paths(
        paths, directories=("video_features", "query_features", "video_chain_features"),
        files=("query_chain_json",),)
    print("Feature construction complete: " + ", ".join(f"{key}={value}" for key, value in stats.items()))


def run_scac_pipeline(config, stage):
    if stage != "features" and config["models"]["feature_encoder"] != "blip":
        raise ValueError("Retrieval and localization require BLIP1 features; set models.feature_encoder to blip")
    if stage in ("features", "all"):
        prepare_features(config)
    if stage == "features":
        return

    paths = config["paths"]
    result_dir = PROJECT_ROOT / "results" / config["dataset"]
    result_dir.mkdir(parents=True, exist_ok=True)
    retrieval_result = result_dir / "retrieval.pkl"
    intervals = result_dir / "top200_intervals.jsonl"
    logging.basicConfig(
        filename=result_dir / "eval.log", level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s", encoding="utf-8",)

    if stage in ("retrieve", "all"):
        _validate_paths(paths, directories=("query_features", "video_chain_features"))
        from localization.event_chain_retrieval import event_chain_cross_modal_retrieval

        print("[2/4] Event-Chain-Based Cross-Modal Retrieval")
        mes, r1, r5, r10, r20, r50, r100, all_scores = event_chain_cross_modal_retrieval(
            paths["query_features"], paths["video_chain_features"]
        )
        saved = [
            {"r1": r1}, {"r5": r5}, {"r10": r10}, {"r20": r20},
            {"r50": r50}, {"r100": r100}, {"similarity_scores_all": all_scores},
        ]
        _write_pickle(retrieval_result, saved)
        logging.info("Retrieval recall: %s", mes)
        print(f"Retrieval results: {retrieval_result}")
    if stage == "retrieve":
        return

    _validate_paths(
        paths, directories=("query_features", "video_features"),
        files=("query_chain_json",),)
    if not retrieval_result.is_file():
        raise FileNotFoundError(f"Missing retrieval results; run the retrieve stage first: {retrieval_result}")
    result = _load_top_candidates(retrieval_result)
    if stage in ("select", "all"):
        from localization.synergy_calibration import generate_candidate_proposals

        print("[3/4] Proposal Generation for the top 200 candidates")
        generate_candidate_proposals(
            paths["query_chain_json"], config["dataset"], result,
            23, 0.5, logging, intervals,
            video_features=paths["video_features"], query_features=paths["query_features"],
            device="cuda",
        )
        print(f"Candidate intervals: {intervals}")
    if stage == "select":
        return

    if not intervals.is_file():
        raise FileNotFoundError(f"Missing candidate intervals; run the select stage first: {intervals}")
    from localization.synergy_calibration import synergy_calibration_localization

    print("[4/4] Synergy-Calibration Mechanism")
    details = synergy_calibration_localization(
        paths["query_chain_json"], config["dataset"], result,
        23, 0.5, logging, 1, 0.3, 1,
        interval_path=intervals, return_details=True,
        video_features=paths["video_features"], query_features=paths["query_features"],
        device="cuda",)
    _write_pickle(result_dir / "localization.pkl", details)
    _write_json(result_dir / "metrics.json", details["metrics"])
    print(f"Localization results: {result_dir / 'localization.pkl'}")
    print(f"Evaluation metrics: {result_dir / 'metrics.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "act.json"))
    parser.add_argument(
        "--stage", choices=("features", "retrieve", "select", "localize", "all"), default="all")
    args = parser.parse_args(argv)
    run_scac_pipeline(load_config(args.config), args.stage)


if __name__ == "__main__":
    main()
