import os, sys, torch
from transformers import AutoTokenizer

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GPTConfig, CKPT_DIR, HF_TOKEN    
from model import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(os.path.join(CKPT_DIR, "ckpt.pt"), map_location=device)
model = GPT(GPTConfig(**ck["model_cfg"])).to(device)
model.load_state_dict(ck["model"])
model.eval()

tok = AutoTokenizer.from_pretrained("gpt2", token=HF_TOKEN)
prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
ids = torch.tensor([tok.encode(prompt)], device=device)
out = model.generate(ids, max_new_tokens=20)
print(tok.decode(out[0].tolist()))