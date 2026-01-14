import logging
import os
from typing import List, Optional, Tuple, Dict, Any, Union

import igraph as ig
import numpy as np

from .protocols import HippoLLM, HippoEmbedding, HippoVectorStorage
from .stores import HippoStoreManager
from .information_extraction import OpenIE
from .prompts.prompt_template_manager import PromptTemplateManager
from .utils.misc_utils import compute_mdhash_id, text_processing, extract_entity_nodes, flatten_facts

logger = logging.getLogger(__name__)

class HippoEngine:
    """
    The core engine for HippoRAG, refactored to be standalone and protocol-driven.
    It acts as an 'Enhanced Retriever' that maintains an internal association graph
    to improve retrieval recall via Personalized PageRank (PPR).
    """

    def __init__(
        self,
        llm: HippoLLM,
        embeddings: HippoEmbedding,
        vector_storage: HippoVectorStorage,
        embedding_dim: int = 1536
    ):
        
        # 1. Models (Injected)
        self.llm = llm
        self.embedding_model = embeddings
        self.vector_storage = vector_storage
        
        # 2. Stores (Managers)
        # We share the same vector storage for chunks, entities, and facts
        self.chunk_store = HippoStoreManager(self.vector_storage, self.embedding_model, namespace='chunk')
        self.entity_store = HippoStoreManager(self.vector_storage, self.embedding_model, namespace='entity')
        self.fact_store = HippoStoreManager(self.vector_storage, self.embedding_model, namespace='fact')
        
        # 3. Components
        self.openie = OpenIE(llm_model=self.llm)
        self.prompt_template_manager = PromptTemplateManager(
            role_mapping={"system": "system", "user": "user", "assistant": "assistant"}
        )

        
        # 4. Internal Association Graph
        # Maintained in-memory for PPR. In a production scenario, this object
        # should be serialized/persisted locally or in an object store.
        self.graph = ig.Graph(directed=True)
        self.node_to_node_stats = {}
        
        # Mappings required for Graph <-> Store interaction
        self.ent_node_to_chunk_ids = {} # Entity Node -> Set of Chunk IDs
        self.chunk_id_to_node_idx = {}  # Chunk ID -> Graph Node Index
        self.node_name_to_idx = {}      # Node Name -> Graph Node Index

    def index_document(self, doc_content: str, doc_id: str = None):
        """
        Ingests a single document text.
        1. OpenIE Extraction
        2. Vector Storage (Chunks, Facts, Entities)
        3. Internal Graph Update
        """
        if doc_id is None:
            doc_id = compute_mdhash_id(doc_content, prefix="doc-")
            
        logger.info(f"Indexing document/chunk: {doc_id}")
        
        # A. Vector Store - Chunks
        self.chunk_store.insert_strings([doc_content])
        
        # B. Extraction (OpenIE)
        ner_results, triple_results = self.openie.batch_openie({doc_id: {'content': doc_content}})
        extracted_triples = triple_results[doc_id].triples
        
        # C. Process Graph Elements
        chunk_triples = [[text_processing(t) for t in extracted_triples]]
        entity_nodes, chunk_triple_entities = extract_entity_nodes(chunk_triples)
        facts = flatten_facts(chunk_triples)
        
        # D. Vector Store - Entities & Facts
        if entity_nodes:
            self.entity_store.insert_strings(entity_nodes)
        
        if facts:
            fact_strings = [str(f) for f in facts]
            self.fact_store.insert_strings(fact_strings)
            
        # E. Update Internal Graph
        self._update_internal_graph(doc_id, entity_nodes, facts, chunk_triples)
            
    def _update_internal_graph(self, doc_id: str, entities: List[str], facts: List[Tuple], chunk_triples: List[List]):
        """
        Updates the in-memory igraph with new nodes and edges from the document.
        """
        # 1. Add Chunk Node (if not exists)
        if doc_id not in self.node_name_to_idx:
            self.graph.add_vertices(1, attributes={"name": doc_id, "type": "chunk"})
            self.node_name_to_idx[doc_id] = self.graph.vcount() - 1
            
        chunk_idx = self.node_name_to_idx[doc_id]
        
        # 2. Add Entity Nodes
        new_vertices = []
        for ent in entities:
            if ent not in self.node_name_to_idx:
                new_vertices.append({"name": ent, "type": "entity"})
        
        if new_vertices:
            start_idx = self.graph.vcount()
            self.graph.add_vertices(len(new_vertices), attributes=new_vertices)
            for i, v in enumerate(new_vertices):
                self.node_name_to_idx[v["name"]] = start_idx + i
                
        # 3. Add Edges (Entity <-> Entity via Facts)
        # Simplified: We treat facts as edges between entities
        edges_to_add = []
        
        for s, p, o in facts:
            # s, o are entities (already processed in step 2 or exist)
            if s in self.node_name_to_idx and o in self.node_name_to_idx:
                u = self.node_name_to_idx[s]
                v = self.node_name_to_idx[o]
                edges_to_add.append((u, v))
                
        # 4. Add Edges (Chunk <-> Entities)
        # Link the document chunk to the entities it contains
        for ent in entities:
             if ent in self.node_name_to_idx:
                 v = self.node_name_to_idx[ent]
                 edges_to_add.append((chunk_idx, v))
                 # And inverse? HippoRAG usually allows flow back to chunks
                 edges_to_add.append((v, chunk_idx))

        if edges_to_add:
            self.graph.add_edges(edges_to_add)

    def retrieve(self, query: str, top_k: int = 10) -> List[str]:
        """
        Retrieves relevant chunks logic:
        1. Vector Search for related Entities/Facts.
        2. Spread Activation (PPR) from those nodes in the internal graph.
        3. Rank resulting Chunk nodes.
        """
        # 1. Simple Vector Search (Baseline)
        # In full HippoRAG, we search for Facts/Entities that match the query
        # and use them as 'seed nodes' for PPR.
        
        query_vec = self.embedding_model.embed_batch([query])[0]
        # (Assuming vector store search supports returning IDs)
        # Note: chunk_store.search returns chunks. entity_store.search returns entities.
        
        # Let's search for entities to seed our graph walk
        # Warning: entity_store.search might return metadata, we need the entity names
        entity_hits = self.entity_store.search(query, top_k=5)
        
        # Simulating PPR
        # Identify seed nodes in the graph
        seed_indices = []
        for hit in entity_hits:
            # hit is (id, score, metadata)
            # metadata['content'] should be the entity name
            ent_name = hit[2].get('content')
            if ent_name and ent_name in self.node_name_to_idx:
                seed_indices.append(self.node_name_to_idx[ent_name])
                
        if not seed_indices:
            logger.info("No query entities found in graph, falling back to chunk vector search.")
            results = self.chunk_store.search(query, top_k=top_k)
            return [r[2].get('content', '') for r in results]
            
        # Run PPR (Personalized PageRank)
        try:
            # reset_indices: nodes with non-zero restart probability (our seeds)
            ppr_scores = self.graph.personalized_pagerank(
                vertices=self.graph.vs.indices,
                reset_vertices=seed_indices,
                damping=0.85 
            )
            
            # Rank nodes by PPR score
            # We only care about nodes of type 'chunk'
            ranked_nodes = []
            for idx, score in enumerate(ppr_scores):
                node = self.graph.vs[idx]
                if node["type"] == "chunk":
                    ranked_nodes.append((score, node["name"])) # name is doc_id
            
            # Sort by score descending
            ranked_nodes.sort(key=lambda x: x[0], reverse=True)
            
            top_doc_ids = [r[1] for r in ranked_nodes[:top_k]]
            
            # Fetch content for these docs (from store or cache)
            # Limitation: VectorStoreProtocol doesn't have get_by_ids.
            # We might need to rely on the fact that we can't easily fetch content 
            # if we don't have a content store. 
            # For this 'Enhanced Retriever', we might assume we return IDs 
            # or we need a way to fetch.
            
            # Hack/Assumption: We rely on the fact that we indexed them. 
            # Ideally Aether provides a DocumentStore not just VectorStore.
            # For now, we return IDs and let Aether handle content lookup, 
            # OR we try to 'search' for them (inefficient).
            
            return top_doc_ids
            
        except Exception as e:
            logger.error(f"PPR failed: {e}")
            results = self.chunk_store.search(query, top_k=top_k)
            return [r[2].get('content', '') for r in results]
