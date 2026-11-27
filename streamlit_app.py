import os

import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from config import GPTConfig
from model import GPT


def get_setting(name, default=None):
    """Streamlit Secrets first (Streamlit Cloud), then environment / .env (local)."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:       # no secrets.toml present
        pass
    return os.getenv(name, default)


HF_TOKEN = get_setting("HF_TOKEN")                       # only needed if the model repo is private
REPO = get_setting("MODEL_REPO", "chaithanyav09/tinystories-gpt")
CKPT_FILE = get_setting("CKPT_FILE", "ckpt.pt")
torch.set_num_threads(int(get_setting("TORCH_THREADS", "2")))


@st.cache_resource(show_spinner="Downloading and loading the model...")
def load():
    path = hf_hub_download(REPO, CKPT_FILE, token=HF_TOKEN or None)
    ck = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_pretrained("gpt2")              # same GPT-2 BPE used in training
    return model, tok, {"val_loss": ck.get("val_loss"), "iter": ck.get("iter")}


st.set_page_config(page_title="TinyStories GPT", page_icon="📖")
st.title("📖 TinyStories GPT")
st.caption("A ~30M-parameter GPT written from scratch and trained on TinyStories.")

try:
    model, tok, info = load()
except Exception as e:
    st.error(
        f"Could not load `{CKPT_FILE}` from `{REPO}`. If the repo is private, set "
        f"`HF_TOKEN` in the app's Secrets.\n\n`{type(e).__name__}: {e}`"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    max_new_tokens = st.slider("Max new tokens", 1, 300, 150)
    temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.05)
    top_k = st.slider("Top-k", 1, 200, 50)
    st.divider()
    st.caption(f"Model: `{REPO}`")
    if info["val_loss"] is not None:
        st.caption(f"val loss {info['val_loss']:.3f} at iter {info['iter']}")

prompt = st.text_area("Prompt", "Once upon a time", max_chars=1000, height=100)

if st.button("Generate", type="primary", disabled=not prompt.strip()):
    block = model.cfg.block_size
    ids = tok.encode(prompt).ids[-block:]                # keep the last `block` prompt tokens
    x = torch.tensor([ids], dtype=torch.long)
    with st.spinner("Writing..."):
        out = model.generate(x, max_new_tokens, temperature, top_k)
    st.write(tok.decode(out[0].tolist()))