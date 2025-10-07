import argparse
import yaml
import torch
from torch.utils.data import DataLoader
import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_bt25 import BrainDataset, collate_fn
from src.models import CTCModel
from src.text import CharTokenizer
from src.utils import load_config

def main(config_path: str):
    """Main training routine."""
    cfg = load_config(config_path)

    # Setup tokenizer
    tokenizer = CharTokenizer(cfg["text"]["vocab"])

    # Setup datasets and dataloaders
    # Note: You need to create a list of training file paths.
    # This is a placeholder.
    train_files = ["data/train_sample.hdf5"]  # Replace with actual file paths
    dataset = BrainDataset(train_files, tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )

    # Setup model, loss, and optimizer
    model = CTCModel(
        input_size=cfg["model"]["input_size"],
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        vocab_size=len(tokenizer.vocab),
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"]
    )
    ctc_loss = torch.nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)

    # Training loop
    model.train()
    for epoch in range(cfg["training"]["epochs"]):
        for batch in dataloader:
            optimizer.zero_grad()

            log_probs = model(batch["signals"])
            loss = ctc_loss(
                log_probs,
                batch["texts"],
                batch["signal_lengths"],
                batch["text_lengths"],
            )

            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

    # Save model
    os.makedirs(os.path.dirname(cfg["artifacts"]["model_path"]), exist_ok=True)
    torch.save(model.state_dict(), cfg["artifacts"]["model_path"])
    print(f"Model saved to {cfg['artifacts']['model_path']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the config file")
    args = parser.parse_args()
    main(args.config)