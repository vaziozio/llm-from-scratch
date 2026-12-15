# Building an LLM from Scratch

My hands-on implementation of **Build a Large Language Model (From Scratch)** by **Sebastian Raschka**. I'm working through the book step by step, writing the code and experimenting with each component to understand how a large language model works under the hood.

The final goal is to build a GPT-style language model from scratch: prepare text data, implement attention and the Transformer architecture, pretrain the model for next-token prediction, generate text, and fine-tune it for classification and instruction following.

“From scratch” here means implementing the model's components and training logic directly with Python and PyTorch. The project also uses libraries such as `tiktoken` for GPT-2 tokenization.

## Current progress

The notebook covers **working with text data** (Chapter 2) and **coding attention mechanisms** (Chapter 3). The text pipeline turns raw text into input embeddings:

```text
Raw text → Tokens → Token IDs → Input/target batches → Token + position embeddings
```

Implemented and explored so far:

- **Text preprocessing:** loading Edith Wharton's *The Verdict* and splitting text into words and punctuation with regular expressions.
- **Vocabulary construction:** assigning a unique integer ID to each token.
- **Basic tokenizers:** implementing `SimpleTokenizerV1` with encoding and decoding, then extending it in `SimpleTokenizerV2` with unknown-token handling and special tokens such as `<|unk|>` and `<|endoftext|>`.
- **Byte pair encoding (BPE):** using the GPT-2 tokenizer through `tiktoken` and experimenting with encoding and decoding.
- **Next-token prediction samples:** creating input sequences and targets shifted by one token.
- **Sliding-window sampling:** implementing `GPTDatasetV1` and `create_dataloader_v1` with configurable context length, stride, and batch size.
- **Token embeddings:** mapping token IDs to dense vectors with `torch.nn.Embedding`.
- **Positional embeddings:** adding learned position vectors to token embeddings to produce the model's input representations.

The latest example produces input embeddings with shape `[8, 4, 256]`: 8 sequences per batch, 4 tokens per sequence, and 256 dimensions per token.

**Chapter 3 is complete.** The notebook implements:

- **Self-attention:** computing attention scores and context vectors, then adding trainable query, key, and value projections.
- **Causal attention:** masking future tokens before softmax, applying dropout to attention weights, and implementing batched causal self-attention.
- **Multi-head attention:** concatenating independent attention heads, then implementing a batched version that splits the projections across heads.

Next up is assembling the GPT-style Transformer.

## Roadmap

- ✅ **Done:** Preprocess text and build a vocabulary.
- ✅ **Done:** Implement simple tokenizers and explore GPT-2 BPE tokenization.
- ✅ **Done:** Build a sliding-window dataset and data loader.
- ✅ **Done:** Combine token and positional embeddings.
- ✅ **Done:** Implement self-attention, causal attention, and multi-head attention.
- ⬜ **Planned:** Assemble a GPT-style Transformer with normalization, feed-forward layers, and residual connections.
- ⬜ **Planned:** Implement the training and evaluation loops for next-token prediction.
- ⬜ **Planned:** Pretrain the model and experiment with text generation.
- ⬜ **Planned:** Explore loading pretrained weights.
- ⬜ **Planned:** Fine-tune the model for text classification.
- ⬜ **Planned:** Fine-tune the model to follow instructions.

## Repository structure

```text
.
├── llm_from_scratch.ipynb   # Implementations, experiments, and learning notes
├── requirements.txt       # Python dependencies
├── the-verdict.txt         # Sample text used for the data pipeline
└── README.md
```

## Getting started

Create and activate a Python virtual environment from the project directory:

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies and start JupyterLab:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `llm_from_scratch.ipynb` and work through the cells in order.

This is an exploratory learning notebook. One cell intentionally demonstrates a `KeyError` when `SimpleTokenizerV1` encounters an unknown word; continue to the following cells to see how `SimpleTokenizerV2` handles it. The initial download cell currently checks for `the-veridict.txt` instead of `the-verdict.txt`, so it attempts to download the sample text even when the included file is present. You can skip that cell when using the local text file.

## Reference

Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024.

This repository is my personal learning project following the book. The implementations and examples are based on its material, with experiments and notes added as I progress.
