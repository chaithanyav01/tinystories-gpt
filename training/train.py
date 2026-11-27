import os, math
from dataclasses import asdict
import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GPTConfig, TrainConfig, DATA_DIR, CKPT_DIR
from model import GPT

os.makedirs(CKPT_DIR, exist_ok=True)
tc, mc = TrainConfig(), GPTConfig()
device = "cuda"

model = GPT(mc).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

train = np.memmap(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16, mode="r")
val = np.memmap(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16, mode="r")

def get_batch(d):
    ix = np.random.randint(0, len(d) - mc.block_size - 1, tc.batch_size)
    x = np.stack([d[i:i + mc.block_size].astype(np.int64) for i in ix])
    y = np.stack([d[i + 1:i + 1 + mc.block_size].astype(np.int64) for i in ix])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": tc.weight_decay},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=tc.lr, betas=(0.9, 0.95))

def get_lr(it):
    if it < tc.warmup_iters:
        return tc.lr * (it + 1) / tc.warmup_iters
    p = (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters)
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * p))

@torch.no_grad()
def evaluate():
    model.eval()
    losses = []
    for _ in tqdm(range(tc.eval_iters), desc="eval", leave=False):
        x, y = get_batch(val)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)

best = float("inf")
pbar = tqdm(range(tc.max_iters + 1), desc="train", dynamic_ncols=True)
for it in pbar:
    for g in opt.param_groups:
        g["lr"] = get_lr(it)

    if it % tc.eval_every == 0:
        vl = evaluate()
        tqdm.write(f"it {it}  val loss {vl:.3f}")
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "model_cfg": asdict(mc),
                        "iter": it, "val_loss": vl},
                       os.path.join(CKPT_DIR, "ckpt.pt"))   # one file, overwritten

    x, y = get_batch(train)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if it % 50 == 0:    # .item() forces a GPU sync, so only do it now and then
        pbar.set_postfix(loss=f"{loss.item():.3f}",
                         best_val=f"{best:.3f}" if best < float("inf") else "-",
                         lr=f"{get_lr(it):.1e}")