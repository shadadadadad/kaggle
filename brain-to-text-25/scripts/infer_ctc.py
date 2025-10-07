import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader
import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_bt25 import BrainDataset, collate_fn
from src.models import CTCModel
from src.text import CharTokenizer
from src.utils import load_config

def greedy_decode(log_probs, tokenizer):
    """Decodes log probabilities using greedy search."""
    # Collapse repeated tokens and remove blanks
    preds = torch.argmax(log_probs, dim=-1).cpu().numpy()
    decoded_preds = []
    for pred in preds:
        decoded_text = tokenizer.decode(pred, collapse=True)
        decoded_preds.append(decoded_text)
    return decoded_preds

def main(config_path: str):
    """Main inference routine."""
    cfg = load_config(config_path)

    # Setup tokenizer
    tokenizer = CharTokenizer(cfg["text"]["vocab"])

    # Setup test dataset
    # Placeholder for test files, replace with actual paths
    test_files = ["data/test_sample.hdf5"]
    test_dataset = BrainDataset(test_files, tokenizer)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Load model
    model = CTCModel(
        input_size=cfg["model"]["input_size"],
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        vocab_size=len(tokenizer.vocab),
    )
    model.load_state_dict(torch.load(cfg["artifacts"]["model_path"]))
    model.eval()

    # Inference loop
    predictions = []
    with torch.no_grad():
        for batch in test_dataloader:
            log_probs = model(batch["signals"]).permute(1, 0, 2) # (batch, seq, vocab)
            decoded = greedy_decode(log_probs, tokenizer)
            predictions.extend(decoded)

    # Create submission file
    # This assumes test_files are ordered correctly for submission
    submission_df = pd.DataFrame({
        cfg["submission"]["id_column"]: range(len(predictions)),
        cfg["submission"]["text_column"]: predictions,
    })

    output_path = cfg["submission"]["output_path"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission_df.to_csv(output_path, index=False)
    print(f"Submission file created at {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the config file")
    args = parser.parse_args()
    main(args.config)