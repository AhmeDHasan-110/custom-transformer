# Custom Transformer Implementation in PyTorch

A clean, easy-to-understand, and flexible implementation of the original Transformer architecture in PyTorch. This repository provides a custom-built Transformer from scratch, suitable for sequence-to-sequence tasks, research, and educational purposes.

## Repository Structure

```text
custom-transformer/
├── transformer.py      # Core implementation of the Transformer model
├── example_usage.py    # Example demonstrating how to initialize and run the model
├── requirements.txt    # Required dependencies (only PyTorch)
├── .gitignore          # Standard Python gitignore
└── README.md           # Project documentation
```

## Features

- **Built from scratch**: Complete implementation of the Transformer including Self-Attention, Multi-Head Attention, Positional Encoding, etc.
- **Customizable**: Easy to tweak hyperparameters like number of heads, embedding dimensions, number of layers, and dropout rates.
- **Masking Supported**: Accurately includes both padding masks and look-ahead (autoregressive) masks for decoder stability.
- **Clean API**: Modular classes that can be detached and used individually (`EncoderLayer`, `DecoderLayer`, `MultiHeadAttention`).

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AhmeDHasan-110/custom-transformer.git
   cd custom-transformer
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can find a complete working demonstration in `example_usage.py`. The model requires your chosen source and target vocabulary sizes, along with your desired embedding dimensions.

```python
import torch
from transformer import Transformer

model = Transformer(
    d_model=256,
    max_seq_len=100,
    num_layers=4,
    num_heads=8,
    d_ff=512,
    src_vocab_size=5000,
    trg_vocab_size=5000,
    p_dropout=0.1,
    pad_id=0
)

# Create dummy input sequences (batch_size=32, seq_len=50)
src_idx = torch.randint(1, 5000, (32, 50))
trg_idx = torch.randint(1, 5000, (32, 50))

# Forward pass
outputs = model(src_idx, trg_idx)
print(outputs.shape) # Output shape: (32, 50, 5000)
```

## Details on Architecture

The `transformer.py` file contains several key building blocks:
- `PositionalEncoder`: Helps the model understand the order of words in a sentence.
- `MultiHeadAttention`: Allows the model to focus on different parts of the input sequence at the same time.
- `FeedForward`: A simple neural network layer applied to each word individually to process its meaning.
- `EncoderLayer` / `DecoderLayer`: The main blocks that make up the encoder and decoder halves of the model.
- `Transformer`: The top-level model that puts all these pieces together.