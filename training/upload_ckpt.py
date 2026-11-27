"""Upload checkpoints/ckpt.pt to a Hugging Face model repo (creates the repo if needed).

Usage:
    python -m training.upload_ckpt                 # uses MODEL_REPO from .env
    python -m training.upload_ckpt user/repo-name

Needs HF_TOKEN in .env with WRITE permission (the app itself only needs a read token).
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import HfApi

from config import CKPT_DIR, HF_TOKEN

repo = sys.argv[1] if len(sys.argv) > 1 else os.getenv("MODEL_REPO", "chaithanyav09/tinystories-gpt")
path = os.path.join(CKPT_DIR, "ckpt.pt")
assert HF_TOKEN, "Set HF_TOKEN (write access) in .env"
assert os.path.exists(path), f"{path} not found - run `python -m training.train` first"

api = HfApi(token=HF_TOKEN)
api.create_repo(repo, repo_type="model", exist_ok=True)      # public by default; add private=True if you prefer
api.upload_file(path_or_fileobj=path, path_in_repo="ckpt.pt", repo_id=repo, repo_type="model")
print(f"Uploaded to https://huggingface.co/{repo}")