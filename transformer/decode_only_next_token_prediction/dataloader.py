from torch.utils.data import Dataset, DataLoader
import torch

class TextDataset(Dataset):
    def __init__(self, data, block_size):
        super().__init__()
        self.data = data
        self.block_size = block_size # T

    """
    x: [i : i + block_size]
    y: [i + 1: i + 1 + block_size]
    we wanna find the maximum (i + 1) which can generate a valid y index range
    len = max(i + 1), with i + 1 + block_size - 1 = len(data) - 1

    i + 1 + block_size - 1 = len(data) - 1
    so i = len(data) - block_size - 1
    so, len = i + 1 = len(data) - block_size
    """
    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = torch.as_tensor(self.data[idx : idx + self.block_size], dtype=torch.long)
        y = torch.as_tensor(self.data[idx + 1 : idx + 1 + self.block_size], dtype=torch.long)
        return x, y
