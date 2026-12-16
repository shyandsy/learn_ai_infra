"""
Target:
1. build a vocabulary(unique token set) and bijection between token IDs and token
2. split training and validation data set, and store in tr.bin and val.bin
"""
import numpy as np
import torch
from dataloader import TextDataset
from torch.utils.data import DataLoader

class Prepare:
    TRAINING_RATIO = 0.9
    def __init__(self, filename, batch_size: int, block_size: int):
        self.filename = filename
        self.batch_size = batch_size
        self.block_size = block_size
        self.vocabulary = []
        self.token_to_id = {}

        # load data
        try:
            with open(filename, encoding="utf-8") as f:
                self.text = f.read()
        except FileNotFoundError as err:
            raise FileNotFoundError(f"File not found: {self.filename}") from err
        
    def prepare(self) -> tuple[DataLoader, DataLoader]:
        self._process()
        self._split()
        return self.tr_loader, self.val_loader

    def _process(self):
        self.vocabulary = sorted(list(set(self.text)))
        self.token_to_id = { token: idx for idx, token in enumerate(self.vocabulary)}

        print(self.token_to_id)
    
        # convert text to uint8 index
        self.data = torch.tensor([self.token_to_id[token] for token in self.text], dtype=torch.long)
        
        print("unique tokens: ", self.data[0], self.data[1])

    def _split(self):
        training_size = int(len(self.data) * Prepare.TRAINING_RATIO)
        
        tr_set = self.data[:training_size]
        val_set = self.data[training_size:]
        
        tr_set = TextDataset(tr_set, block_size=self.block_size)
        val_set = TextDataset(val_set, block_size=self.block_size)
    
        self.tr_loader = DataLoader(tr_set,  
            batch_size=self.batch_size, 
            shuffle=True, 
            drop_last=True,
            pin_memory=True,
            num_workers=4,)
        self.val_loader = DataLoader(val_set, 
            batch_size=self.batch_size,
            shuffle=True, 
            drop_last=True,
            pin_memory=True,
            num_workers=4,)

    def vocab_size(self) -> int:
        return len(self.vocabulary)
    
