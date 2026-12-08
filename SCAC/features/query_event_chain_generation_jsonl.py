"""Query Event Chain Generation (SCAC Section III-B) with one video annotation object per JSONL line."""

try:
    from .query_event_chain_generation import main
except ImportError:
    from query_event_chain_generation import main


if __name__ == "__main__":
    main(jsonl=True)
