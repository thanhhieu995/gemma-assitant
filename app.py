from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time
from peft import PeftModel

# -------------------------
# Khởi tạo FastAPI
# -------------------------
app = FastAPI(title="Gemma 270M LoRA Streaming API")

# -------------------------
# Load tokenizer & fine-tuned model
# -------------------------
device = torch.device("cpu")
# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "./gemma-3-270m-it",
    device_map={"": "cpu"},
    dtype=torch.float32
)

# Load LoRA weights
model = PeftModel.from_pretrained(base_model, "./gemma_lora_finetuned")
model.to(device)
# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("./gemma_lora_finetuned", use_fast=False)

# -------------------------
# Request body
# -------------------------
class Query(BaseModel):
    prompt: str

# -------------------------
# Config generation
# -------------------------
MAX_NEW_TOKENS = 200
STREAM_DELAY = 0.005

# -------------------------
# Build prompt chuẩn LoRA
# -------------------------
def build_prompt(user_input: str):
    """
    Format giống lúc train:
    Instruction: <user_input>
    Response:
    """
    return f"Instruction: {user_input}\nResponse:"

# -------------------------
# Streaming generator
# -------------------------
def stream_response(prompt: str):
    inputs = tokenizer(prompt, return_tensors="pt")
    input_len = inputs.input_ids.shape[1]

    # Giới hạn max_new_tokens dựa trên context
    max_model_tokens = 2048
    max_new_tokens = max(1, min(MAX_NEW_TOKENS, max_model_tokens - input_len - 50))
    
    # Sinh output
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,          # sampling để tránh lặp
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    # Decode output
    # Decode output full
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Remove prompt prefix
    if decoded.startswith(prompt):
        answer = decoded[len(prompt):].strip()
    else:
        answer = decoded.strip()

    stop_tokens = ["\nInstruction:", "\nResponse:"]
    for stop in stop_tokens:
        if stop in answer:
            answer = answer.split(stop)[0].strip()
            
    final_answer = ""
    for ch in answer:
        final_answer += ch
        yield ch
        time.sleep(STREAM_DELAY)

# -------------------------
# Endpoint chat streaming
# -------------------------
@app.post("/chat")
def chat_stream(query: Query):
    try:
        prompt = build_prompt(query.prompt)
        return StreamingResponse(stream_response(prompt), media_type="text/plain")
    except Exception as e:
        return {"error": str(e)}

# -------------------------
# Reset model (không cần chat history)
# -------------------------
@app.post("/reset")
def reset():
    return {"message": "No chat history kept, nothing to reset"}
