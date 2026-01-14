import os
import sys

# Mock resource module for Windows if missing
# This must serve before other imports to prevent vllm crash
if sys.platform == 'win32':
    class Resource:
        def getrusage(self, *args, **kwargs): return None
        def struct_rusage(self, *args, **kwargs): return None
        RUSAGE_SELF = 0
    
    sys.modules['resource'] = Resource()

import argparse
import logging
from dotenv import load_dotenv
load_dotenv()

# Set this to your OpenRouter key if testing OpenRouter, or OpenAI key if testing OpenAI via litellm
# os.environ['OPENROUTER_API_KEY'] = 'sk-or-...'
# os.environ['OPENAI_API_KEY'] = 'sk-...'

from hipporag import HippoRAG



def main():
    # Example docs
    docs = [
        "Albert Einstein was a theoretical physicist.",
        "He developed the theory of relativity.",
        "Einstein was born in Germany.",
        "Marie Curie was a physicist and chemist.",
        "She conducted pioneering research on radioactivity.",
        "Curie was the first woman to win a Nobel Prize."
    ]

    save_dir = 'outputs/litellm_demo'
    
    # Use litellm: prefix. 
    # Example: litellm:gpt-4o-mini or litellm:openrouter/anthropic/claude-3-haiku
    llm_model_name = 'litellm:openrouter/nvidia/nemotron-3-nano-30b-a3b:free' 
    
    # embedding_model_name = 'text-embedding-3-small' 
    # Use a free local model from Hugging Face
    embedding_model_name = 'Transformers/sentence-transformers/all-MiniLM-L6-v2'

    print(f"Initializing HippoRAG with LLM: {llm_model_name}")
    try:
        hipporag = HippoRAG(save_dir=save_dir,
                            llm_model_name=llm_model_name,
                            embedding_model_name=embedding_model_name)

        print("Indexing documents...")
        hipporag.index(docs=docs)

        queries = [
            "Who developed the theory of relativity?",
            "What did Marie Curie research?"
        ]

        # Gold data for evaluation (optional for simple demo but good for structure)
        gold_docs = [
            ["Albert Einstein was a theoretical physicist.", "He developed the theory of relativity."],
            ["Marie Curie was a physicist and chemist.", "She conducted pioneering research on radioactivity."]
        ]
        answers = [
            ["Albert Einstein"],
            ["Radioactivity"]
        ]

        print("Running QA...")
        result = hipporag.rag_qa(queries=queries,
                                 gold_docs=gold_docs,
                                 gold_answers=answers)
        
        print("\nQA Result:")
        print(result)
        
    except Exception as e:
        print(f"\nError occurred: {e}")
        print("Please ensure you have set the necessary API keys (OPENAI_API_KEY, OPENROUTER_API_KEY, etc.)")

if __name__ == "__main__":
    main()
