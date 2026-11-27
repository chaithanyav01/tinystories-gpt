import os
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, TrainConfig, HF_TOKEN

os.makedirs(DATA_DIR, exist_ok=True)
tok = AutoTokenizer.from_pretrained("gpt2", token=HF_TOKEN)     # tokenizer only; the model is ours
eot = tok.eos_token_id
ds = load_dataset("roneneldan/TinyStories", token=HF_TOKEN)  # ~2.1M stories, 0.5B tokens

def encode(batch):
    ids = [x + [eot] for x in tok(batch["text"])["input_ids"]]
    return {"ids": ids, "len": [len(x) for x in ids]}

for split, name in [("train", "train"), ("validation", "val")]:
    d = ds[split]
    if TrainConfig.n_stories and split == "train":
        d = d.select(range(TrainConfig.n_stories))
    d = d.map(encode, batched=True, remove_columns=d.column_names, num_proc=4)
    total = int(np.sum(d["len"], dtype=np.uint64))
    arr = np.memmap(os.path.join(DATA_DIR, f"{name}.bin"), dtype=np.uint16,
                    mode="w+", shape=(total,))
    pos = 0
    for i in range(0, len(d), 10000):
        chunk = d[i:i + 10000]["ids"]
        flat = np.fromiter((t for s in chunk for t in s), dtype=np.uint16)
        arr[pos:pos + len(flat)] = flat
        pos += len(flat)
    arr.flush()
    print(name, total, "tokens")