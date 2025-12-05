import os
import json
import torch
import faiss
import pickle
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer

def model_fn(model_dir):
    print("Loading models...")
    print(f"DEBUG: Model Directory: {model_dir}")
    
    # Look in artifacts/ subdirectory
    index_path = os.path.join(model_dir, "artifacts", "index.faiss")
    docstore_path = os.path.join(model_dir, "artifacts", "docstore.pkl")
    
    # Debug check
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"CRITICAL: {index_path}")
    if not os.path.exists(docstore_path):
        raise FileNotFoundError(f"CRITICAL: {docstore_path}")
    
    print(f"✓ Found index at: {index_path}")
    print(f"✓ Found docstore at: {docstore_path}")
    
    # Load FAISS
    index = faiss.read_index(index_path)
    
    # Load Docstore
    with open(docstore_path, "rb") as f:
        docs = pickle.load(f)
        
    # Load Embedding Model (PubMedBERT)
    # We load this to embed the USER QUERY at runtime
    embedder = SentenceTransformer("NeuML/pubmedbert-base-embeddings")
    
    # 2. Load LLM (BioMistral-7B)
    # We load in 4-bit or 8-bit to save GPU memory if needed, 
    # otherwise float16 is standard for 7B on A10g/T4
    llm_model_id = "BioMistral/BioMistral-7B"
    
    tokenizer = AutoTokenizer.from_pretrained(llm_model_id)
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # Create a generation pipeline
    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        return_full_text = False
    )
    
    print("All models loaded successfully.")
    
    return {
        "index": index,
        "docs": docs,
        "embedder": embedder,
        "llm_pipeline": text_generator
    }

def predict_fn(data, model_objects):
    """
    1. Receive query.
    2. Embed query.
    3. Retrieve context from FAISS.
    4. Pass context + query to LLM.
    """
    payload = json.loads(data)
    query = payload.get("inputs", "")
    parameters = payload.get("parameters", {})
    
    if not query:
        return {"error": "No input provided"}

    # Unpack objects
    index = model_objects["index"]
    docs = model_objects["docs"]
    embedder = model_objects["embedder"]
    llm = model_objects["llm_pipeline"]
    
    # --- RETRIEVAL STEP ---
    # 1. Embed the query
    query_embedding = embedder.encode([query])
    
    # 2. Search FAISS (Get top 3 chunks)
    k = 3
    D, I = index.search(query_embedding, k)
    
    # 3. Extract text
    retrieved_contexts = [docs[i] for i in I[0]]
    context_str = "\n\n".join(retrieved_contexts)
    
    # --- GENERATION STEP ---
    # Construct Prompt (BioMistral/Mistral format)
    # [INST] Instruction + Context [/INST] Answer
    
    prompt_template = f"""
You are a helpful medical assistant. Use ONLY the following context to answer the question.

Context:
{context_str}

Question:
{query}

Answer:
"""
    
    # Generate
    output = llm(prompt_template, **parameters)
    generated_text = output[0]['generated_text']

    return {
        "generated_text": generated_text,
        "retrieved_context": retrieved_contexts
    }

def input_fn(request_body, content_type):
    if content_type == "application/json":
        return request_body  # your predict_fn already does json.loads
    raise ValueError(f"Unsupported content type: {content_type}")

def output_fn(prediction, content_type):
    if content_type == "application/json":
        return json.dumps(prediction)
    raise ValueError(f"Unsupported content type: {content_type}")