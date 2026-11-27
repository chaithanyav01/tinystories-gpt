# TinyStories GPT

A small GPT (~30M parameters) written from scratch in PyTorch, trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), and served
with FastAPI.

## Structure

```
├── app.py                    API server
├── model.py                  GPT model
├── config.py                 settings and paths
├── requirements.txt          serving dependencies
├── requirements-train.txt    training dependencies
├── render.yaml               Render deploy settings
├── .env.example              environment variable template
└── training/
    ├── prepare_data.py       download and tokenize the dataset
    ├── train.py              train the model
    └── generate.py           generate stories
```

## Setup

```bash
git clone https://github.com/chaithanyav01/tinystories-gpt.git
cd tinystories-gpt
pip install -r requirements-train.txt
cp .env.example .env      # add your Hugging Face token
```

## Train

```bash
python -m training.prepare_data
python -m training.train
python -m training.generate "Once upon a time"
```

Settings (model size, batch size, number of stories) are in `config.py`.

## Run the API

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000
```

```bash
curl -X POST localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "One day, a little dog"}'
```

Docs: http://localhost:8000/docs
