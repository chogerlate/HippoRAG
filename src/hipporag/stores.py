from typing import List, Dict, Any, Union, Tuple
import numpy as np
import logging
from .protocols import HippoVectorStorage, HippoEmbedding
from .utils.misc_utils import compute_mdhash_id

logger = logging.getLogger(__name__)

class HippoStoreManager:
    """
    Manages the logic of chunking, hashing, embedding, and interacting with the abstract VectorStorage.
    Replaces the Aether-specific Adapter.
    """
    
    def __init__(self, storage: HippoVectorStorage, embedding_model: HippoEmbedding, namespace: str):
        self.storage = storage
        self.embedding_model = embedding_model
        self.namespace = namespace
    
    def insert_strings(self, texts: List[str]):
        """
        Encodes texts and upserts them into the storage.
        """
        if not texts:
            return

        # 1. Compute IDs
        # We use simple naming conventions or MD5 for consistency
        hash_ids = [compute_mdhash_id(t, prefix=self.namespace + "-") for t in texts]
        
        # 2. Embed
        # embedding_model returns List[List[float]] or np.ndarray
        embeddings = self.embedding_model.embed_batch(texts)
        
        # 3. Upsert
        for i, text in enumerate(texts):
            vec = embeddings[i]
            if hasattr(vec, 'tolist'): # Handle numpy
                vec = vec.tolist()
            
            metadata = {
                "content": text,
                "namespace": self.namespace,
                "type": self.namespace
            }
            
            try:
                self.storage.upsert(id=hash_ids[i], vector=vec, metadata=metadata)
            except Exception as e:
                logger.error(f"Failed to upsert {hash_ids[i]}: {e}")

    def search(self, query_text: str, top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Performs vector search logic.
        """
        if not query_text:
            return []
            
        embeddings = self.embedding_model.embed_batch([query_text])
        if not embeddings:
            return []
            
        query_vec = embeddings[0]
        if hasattr(query_vec, 'tolist'):
            query_vec = query_vec.tolist()
            
        results = self.storage.search(query_vector=query_vec, top_k=top_k)
        return results
