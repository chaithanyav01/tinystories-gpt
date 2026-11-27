import os

import torch
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from config import GPTConfig, HF_TOKEN      # loads .env locally; on Render use dashboard env vars
from model import GPT

REPO = os.getenv("MODEL_REPO", "chaithanyav09/tinystories-gpt")
CKPT_FILE = os.getenv("CKPT_FILE", "ckpt.pt")
torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))

# ---- load model and tokenizer once at startup ----
ckpt_path = hf_hub_download(REPO, CKPT_FILE, token=HF_TOKEN)
ck = torch.load(ckpt_path, map_location="cpu")
model = GPT(GPTConfig(**ck["model_cfg"]))
model.load_state_dict(ck["model"])
model.eval()
tok = Tokenizer.from_pretrained("gpt2")     # same GPT-2 BPE used in training
BLOCK = model.cfg.block_size

app = FastAPI(title="TinyStories GPT")


class GenerateRequest(BaseModel):
    prompt: str = Field("Once upon a time", min_length=1, max_length=1000)
    max_new_tokens: int = Field(150, ge=1, le=300)
    temperature: float = Field(0.8, ge=0.1, le=2.0)
    top_k: int = Field(50, ge=1, le=200)


@app.get("/")
def root():
    return {"model": REPO, "val_loss": ck.get("val_loss"), "iter": ck.get("iter")}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate")
def generate(req: GenerateRequest):
    ids = tok.encode(req.prompt).ids[-BLOCK:]          # keep the last BLOCK prompt tokens
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, req.max_new_tokens, req.temperature, req.top_k)
    return {"prompt": req.prompt, "text": tok.decode(out[0].tolist())}