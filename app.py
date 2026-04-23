import os
import torch
import math
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Optional, List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Gemma 4 E2B API with Logprobs")

# Model configuration
MODEL_NAME = "google/gemma-4-E2B-it"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model and tokenizer
logger.info(f"Loading model {MODEL_NAME} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if device == "cuda":
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization_config,
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
logger.info("Model loaded successfully!")

def sanitize_logprob(val: float) -> float:
    if math.isinf(val) or math.isnan(val):
        return -9999.0 if val < 0 else 9999.0
    return val

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    return_logprobs: Optional[bool] = False
    top_logprobs: Optional[int] = 5  # Number of top logprobs to return

class TokenLogprob(BaseModel):
    token: str
    logprob: float
    
class LogprobInfo(BaseModel):
    token: str
    logprob: float
    top_logprobs: Optional[List[TokenLogprob]] = None

class GenerateResponse(BaseModel):
    generated_text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    logprobs: Optional[List[LogprobInfo]] = None

@app.get("/")
def read_root():
    return {
        "message": "Gemma 4 E2B API is running!",
        "model": MODEL_NAME,
        "device": device,
        "endpoints": {
            "generate": "/generate",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": MODEL_NAME}

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    try:
        # Tokenize input
        inputs = tokenizer(request.prompt, return_tensors="pt").to(device)
        prompt_tokens = inputs.input_ids.shape[1]
        
        # Generate with logprobs if requested
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=request.return_logprobs,  # Enable logprobs
                pad_token_id=tokenizer.eos_token_id,
            )
        
        # Decode generated text
        generated_ids = outputs.sequences[0][prompt_tokens:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        completion_tokens = len(generated_ids)
        
        # Process logprobs if requested
        logprobs_data = None
        if request.return_logprobs and hasattr(outputs, 'scores'):
            logprobs_data = []
            scores = outputs.scores  # List of tensors, one per generated token
            
            for idx, score_tensor in enumerate(scores):
                # Convert logits to log probabilities
                log_probs = torch.nn.functional.log_softmax(score_tensor[0], dim=-1)
                
                # Get the token that was actually selected
                selected_token_id = generated_ids[idx].item()
                selected_logprob = sanitize_logprob(log_probs[selected_token_id].item())
                selected_token = tokenizer.decode([selected_token_id])
                
                # Get top k logprobs
                top_logprobs_list = None
                if request.top_logprobs and request.top_logprobs > 0:
                    top_k_logprobs, top_k_indices = torch.topk(log_probs, k=min(request.top_logprobs, len(log_probs)))
                    top_logprobs_list = [
                        TokenLogprob(
                            token=tokenizer.decode([idx.item()]),
                            logprob=sanitize_logprob(logprob.item())
                        )
                        for logprob, idx in zip(top_k_logprobs, top_k_indices)
                    ]
                
                logprobs_data.append(LogprobInfo(
                    token=selected_token,
                    logprob=selected_logprob,
                    top_logprobs=top_logprobs_list
                ))
        
        return GenerateResponse(
            generated_text=generated_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            logprobs=logprobs_data
        )
        
    except Exception as e:
        logger.error(f"Error during generation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
