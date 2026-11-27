import os
from dataclasses import dataclass
from dotenv import load_dotenv
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(ROOT, ".env"))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
HF_TOKEN = os.getenv("HF_TOKEN") 

@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1

@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 200
    max_iters: int = 5000
    eval_every: int = 250
    eval_iters: int = 20
    grad_clip: float = 1.0
    weight_decay: float = 0.1
    n_stories: int = 2_000     # None = all ~2.1M stories