try:
    from .query_event_chain_generation import main
except ImportError:
    from query_event_chain_generation import main


if __name__ == "__main__":
    main(jsonl=True)
