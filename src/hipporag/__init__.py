try:
    from .HippoRAG import HippoRAG
except ImportError as e:
    import logging
    logging.getLogger(__name__).warning(f"Could not import HippoRAG: {e}")
    # On Windows or environments without vllm, this allows other modules (like llm.litellm) to be used.