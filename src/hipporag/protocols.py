from typing import List, Dict, Any, Tuple, Protocol, Union
import numpy as np

class HippoLLM(Protocol):
    """
    Protocol for Language Models used by HippoEngine.
    Matches the signature expected by OpenIE.
    """
    def infer(self, chat: List[Dict[str, str]], **kwargs) -> Tuple[str, Dict[str, Any], bool]:
        """
        Synchronous inference.
        Args:
            chat: List of message dicts {'role': 'user', 'content': '...'}
        Returns:
            Tuple of (response_content, metadata, cache_hit)
        """
        ...

class HippoEmbedding(Protocol):
    """
    Protocol for Embedding Models.
    """
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of strings.
        Returns: List of embedding vectors (floats).
        """
        ...

class HippoVectorStorage(Protocol):
    """
    Protocol for the low-level Vector Database interaction.
    External systems (like Aether) implement this.
    """
    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        """
        Insert or Update a single vector.
        """
        ...
        
    def search(self, query_vector: List[float], top_k: int) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for nearest vectors.
        Returns: List of (id, score, metadata)
        """
        ...
