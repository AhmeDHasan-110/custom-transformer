import torch
from transformer import Transformer

def main():
    # Define hyperparameters
    vocab_size = 5000
    d_model = 256
    max_seq_len = 100
    num_layers = 4
    num_heads = 8
    d_ff = 512
    p_dropout = 0.1
    pad_id = 0

    print("Initializing the Transformer model...")
    # Initialize the model
    model = Transformer(
        d_model=d_model,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        src_vocab_size=vocab_size,
        trg_vocab_size=vocab_size,
        p_dropout=p_dropout,
        pad_id=pad_id
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    # Create dummy integer data representing sequences of tokens
    batch_size = 8
    seq_len = 50
    # random integers between 1 and vocab_size (0 for padding)
    src_data = torch.randint(1, vocab_size, (batch_size, seq_len))
    trg_data = torch.randint(1, vocab_size, (batch_size, seq_len))
    
    print(f"Source batch shape: {src_data.shape}")
    print(f"Target batch shape: {trg_data.shape}")

    # 4. Perform a forward pass
    print("\nRunning forward pass...")
    logits = model(src_data, trg_data)
    
    print(f"Output logits shape: {logits.shape}")
    print("Expected Shape: (batch_size, seq_len, trg_vocab_size) -> "
          f"({batch_size}, {seq_len}, {vocab_size})")

if __name__ == "__main__":
    main()
