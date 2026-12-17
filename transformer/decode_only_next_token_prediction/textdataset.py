import torch
from torch.utils.data import Dataset

"""
input: the given text
output: pairs of X-Y 
"""
class TextDataset(Dataset):
    def __init__(self, text_token_ids: list[int], T: int):
        # calculate the size of dataset (formular proof shows above)
        self.T = T
        self.text_token_ids = torch.as_tensor(text_token_ids, dtype=torch.long)
        self.size = len(text_token_ids) - T

    def __getitem__(self, idx: int):
        x = torch.as_tensor(self.text_token_ids[idx : idx+self.T], dtype=torch.long)
        y = torch.as_tensor(self.text_token_ids[idx+1 : idx+1+self.T], dtype=torch.long)
        return x, y
        
    def __len__(self):
        return self.size