import os
import torch
import math
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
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
        dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization_config,
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
logger.info("Model loaded successfully!")

def sanitize_logprob(val: float) -> float:
    if math.isinf(val) or math.isnan(val):
        return -9999.0 if val < 0 else 9999.0
    return val

class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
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
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            prompt_text = tokenizer.apply_chat_template([{"role": "user", "content": request.prompt}], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        else:
            inputs = tokenizer(request.prompt, return_tensors="pt").to(device)
            
        prompt_tokens = inputs.input_ids.shape[1]
        
        # Collect extra parameters (like do_sample, max_new_tokens)
        extra_kwargs = request.model_extra or {}
        
        # Determine max_new_tokens (fallback to max_tokens if not provided in extra)
        max_new_tokens = extra_kwargs.pop("max_new_tokens", request.max_tokens)
        
        # Determine do_sample (fallback to True if not provided in extra)
        do_sample = extra_kwargs.pop("do_sample", True)

        # Process generation or logprobs
        logprobs_data = None
        
        if request.return_logprobs:
            # User wants ONLY prompt logprobs and NO generated text
            with torch.no_grad():
                outputs = model(**inputs)
            
            generated_text = ""
            completion_tokens = 0
            logprobs_data = []
            
            # Shift logits and labels so that token at index i predicts token at index i+1
            shift_logits = outputs.logits[0, :-1, :].contiguous()
            shift_labels = inputs.input_ids[0, 1:].contiguous()
            
            # The very first token doesn't have a logprob from a previous token prediction
            first_token_id = inputs.input_ids[0, 0].item()
            first_token_str = tokenizer.decode([first_token_id])
            logprobs_data.append(LogprobInfo(
                token=first_token_str,
                logprob=0.0,
                top_logprobs=None
            ))
            
            for idx in range(len(shift_labels)):
                log_probs = torch.nn.functional.log_softmax(shift_logits[idx], dim=-1)
                
                selected_token_id = shift_labels[idx].item()
                selected_logprob = sanitize_logprob(log_probs[selected_token_id].item())
                selected_token = tokenizer.decode([selected_token_id])
                
                top_logprobs_list = None
                if request.top_logprobs and request.top_logprobs > 0:
                    top_k_logprobs, top_k_indices = torch.topk(log_probs, k=min(request.top_logprobs, len(log_probs)))
                    top_logprobs_list = [
                        TokenLogprob(
                            token=tokenizer.decode([k_idx.item()]),
                            logprob=sanitize_logprob(k_lp.item())
                        )
                        for k_lp, k_idx in zip(top_k_logprobs, top_k_indices)
                    ]
                
                logprobs_data.append(LogprobInfo(
                    token=selected_token,
                    logprob=selected_logprob,
                    top_logprobs=top_logprobs_list
                ))
                
        else:
            # Normal generation without logprobs
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.eos_token_id,
                    **extra_kwargs  # Pass any other extra fields to generate()
                )
            
            # Decode generated text
            generated_ids = outputs[0][prompt_tokens:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            completion_tokens = len(generated_ids)
        
        # Log the complete API interaction clearly
        prompt_to_log = prompt_text if 'prompt_text' in locals() else request.prompt
        
        print("="*50, flush=True)
        print(f"🚀 API CALL - Tokens (In: {prompt_tokens}, Out: {completion_tokens})", flush=True)
        print("="*50, flush=True)
        print("📝 PROMPT GIVEN TO MODEL:", flush=True)
        print(prompt_to_log, flush=True)
        print("-" * 50, flush=True)
        print("🤖 MODEL RESPONSE:", flush=True)
        print(generated_text, flush=True)
        
        if request.return_logprobs and logprobs_data:
            print("-" * 50, flush=True)
            print(f"📊 LOGPROBS (Top {len(logprobs_data)} tokens):", flush=True)
            for lp in logprobs_data[:10]:  # Print first 10 for brevity
                print(f"  '{lp.token}' -> {lp.logprob:.4f}", flush=True)
            if len(logprobs_data) > 10:
                print(f"  ... (and {len(logprobs_data) - 10} more)", flush=True)
        print("="*50 + "\n", flush=True)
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
