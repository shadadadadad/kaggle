import h5py
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class BrainDataset(Dataset):
    """Reads brain signal data and transcripts from HDF5 files."""

    def __init__(self, file_paths, tokenizer):
        self.file_paths = file_paths
        self.tokenizer = tokenizer
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        for file_path in self.file_paths:
            with h5py.File(file_path, "r") as f:
                # Assuming 'spikes' is the key for neural data and 'text' for transcripts
                samples.append(
                    {
                        "signal": torch.tensor(f["spikes"][:], dtype=torch.float32),
                        "text": f["text"][()].decode("utf-8"),
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text_tokens = self.tokenizer.encode(sample["text"])
        return {
            "signal": sample["signal"],
            "text_tokens": torch.tensor(text_tokens, dtype=torch.long),
        }

def collate_fn(batch):
    """Pads sequences to max length in a batch."""
    signals = [item["signal"] for item in batch]
    text_tokens = [item["text_tokens"] for item in batch]

    # Pad signals and text_tokens
    padded_signals = pad_sequence(signals, batch_first=True, padding_value=0.0)
    padded_text = pad_sequence(text_tokens, batch_first=True, padding_value=0)

    # Get sequence lengths
    signal_lengths = torch.tensor([len(s) for s in signals], dtype=torch.long)
    text_lengths = torch.tensor([len(t) for t in text_tokens], dtype=torch.long)

    return {
        "signals": padded_signals,
        "signal_lengths": signal_lengths,
        "texts": padded_text,
        "text_lengths": text_lengths,
    }