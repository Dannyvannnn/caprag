import os
import json
import torch
import faiss
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
import logging
import pickle

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# --- GLOBAL VARIABLES FOR MODEL ARTIFACTS AND COMPONENTS ---
FAISS_INDEX_FILE = "index.faiss" 
DOCSTORE_FILE = "docstore.pkl"
MODEL_ID = 'NeuML/pubmedbert-base-embeddings'

# Global variables to store the loaded components (replaces RAGComponents class)
# These will be initialized in model_fn
EMBEDDER = None
DEVICE = None
MODEL = None
TOKENIZER = None
FAISS_INDEX = None
DOCSTORE = []

# ----------------- Core Functions for SageMaker Endpoint -----------------

def model_fn(model_dir):
    """
    Load the FAISS index, document store, and the Hugging Face embedding model
    into global variables. This function runs once when the container starts.
    """
    global DEVICE, MODEL, TOKENIZER, FAISS_INDEX, DOCSTORE, EMBEDDER

    # 1. Determine the device (CPU or GPU)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 2. Load FAISS Index
    index_path = os.path.join(model_dir, FAISS_INDEX_FILE)
    FAISS_INDEX = faiss.read_index(index_path)

    # 3. Load Document Store (docstore now holds dictionaries/structured data)
    docstore_path = os.path.join(model_dir, DOCSTORE_FILE)
    # EDITED: Use 'rb' (read binary) mode and pickle.load()
    with open(docstore_path, 'rb') as f:
        DOCSTORE = pickle.load(f)

    # 4. Load Hugging Face Embedding Model and Tokenizer
    EMBEDDER = SentenceTransformer(MODEL_ID)

    return None

def embed_query(text_query):
    """
    Generates embedding using SentenceTransformer (Matches Code B).
    """
    global EMBEDDER
    # SentenceTransformer handles tokenization and normalization internally
    # consistent with how it generated the index.
    embedding = EMBEDDER.encode([text_query])
    return embedding.astype("float32")

def retrieve_context(query_embedding, k=3):
    """
    Retrieves chunks. Logic updated to match Code B's simple access pattern.
    """
    global FAISS_INDEX, DOCSTORE

    # Search FAISS
    # query_embedding is already shape (1, 768) from embedder.encode
    D, I = FAISS_INDEX.search(query_embedding, k)
    
    retrieved_context_chunks = []
    
    # Iterate over indices (I[0] because we sent 1 query)
    for i in I[0]:
        if 0 <= i < len(DOCSTORE):
            doc_data = DOCSTORE[i]
            
            # LOGIC FIX: Handle both simple strings (Code B style) and dicts
            if isinstance(doc_data, str):
                retrieved_context_chunks.append(doc_data)
            elif isinstance(doc_data, dict) and 'text' in doc_data:
                retrieved_context_chunks.append(doc_data['text'])
            else:
                logger.warning(f"Skipping doc at index {i}: Unknown format {type(doc_data)}")

    # Remove duplicates
    unique_chunks = list(set(chunk.strip() for chunk in retrieved_context_chunks if chunk and chunk.strip()))
    return unique_chunks

def format_prompt(query, context):
    """
    Formats the retrieved context and the user query into the final prompt 
    that will be fed into the BioMistral LLM, including strict output instructions.
    """
    context_str = "\n".join([f"- {c}" for c in context])

    # Recommended LLM prompt template structure, optimized for structured output
    LLM_prompt = f"""
SYSTEM INSTRUCTION: You are an expert medical and scientific assistant. Use ONLY the provided context to answer the user's question and adhere strictly to the requested output format. If the context does not contain the answer, state clearly that you cannot answer based on the provided information, and set the certainty to 0%.

--- CONTEXT START ---
{context_str}
--- CONTEXT END ---

USER QUESTION: {query}

--- OUTPUT FORMAT INSTRUCTIONS ---
Respond ONLY with the following structure, replacing the placeholders with your generated content:
Short answer: [Yes/No/Maybe]
Long answer: [A detailed, synthesized answer based only on the context.]
Answer’s certainty: [A number between 0-100%]
--- END INSTRUCTIONS ---

ANSWER:
Short answer: 
Long answer:
Answer’s certainty:
"""
    return LLM_prompt.strip()

# ----------------- SageMaker Inference Interface -----------------

def input_fn(request_body, request_content_type):
    """
    Deserialize the request body into the query string.
    We assume the input is a simple JSON object: {"prompt": "..."}
    """
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        query = data.get("prompt", "")
        if not query:
             raise ValueError("JSON input must contain a 'prompt' key.")
        return query
    else:
        # Handle other content types if necessary (e.g., text/plain)
        raise ValueError(f"Unsupported content type: {request_content_type}. Expected 'application/json'.")

def predict_fn(data, model):
    """
    The main inference function that executes the RAG pipeline steps.
    The 'model' argument is ignored since we rely on global variables.
    1. Embed the query.
    2. Retrieve context from FAISS.
    3. Format the final prompt.
    """
    query = data

    # 1. Embed Query
    query_embedding = embed_query(query)
    
    # 2. Retrieve Context (Contexts are extracted from the structured docstore entries)
    context = retrieve_context(query_embedding, k=3)

    # ADDED: Log the retrieved context chunks for error checking/debugging
    logger.info(f"--- RAG RETRIEVAL CHUNKS START ---")
    for i, chunk in enumerate(context):
        # Log each chunk for clarity
        logger.info(f"CHUNK {i+1}: {chunk[:200]}...") # Log first 200 chars for brevity
    logger.info(f"--- RAG RETRIEVAL CHUNKS END ({len(context)} total) ---")
    
    # 3. Format Prompt (Includes strict output instructions for the LLM)
    final_prompt = format_prompt(query, context)
    
    return final_prompt

def output_fn(prediction, accept):
    """
    CRITICAL CHANGE FOR PIPELINE:
    Wrap the text string in a JSON object with the key "inputs".
    This allows the next model in the pipeline (BioMistral) to read it correctly.
    """
    response = {
        "inputs": prediction,
        "parameters": {
            "max_new_tokens": 512,
            "temperature": 0.1,
            "top_p": 0.9
        }
    }
    # Return application/json so the next container knows how to parse it
    return json.dumps(response), "application/json"
