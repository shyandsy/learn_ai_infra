"""

"""
from textdataset import TextDataset
from torch.utils.data import DataLoader

class Prepare:
    TRAING_RATIO = 0.9

    """
    filename: the text filename
    T: the block size
    """
    def __init__(self, filename: str, B: int, T: int):
        self.B = B
        self.T = T
        
        # load the text file 
        try:
            with open(filename, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError as err:
            raise FileNotFoundError(f"File not found: {filename}") from err

        self.vocabulary = list(set(text))
        self.vocabulary.sort()
        self.V = len(self.vocabulary)

        self.token_to_id = {token: id for id, token in enumerate(self.vocabulary)}

        self.text_tokens = [self.token_to_id[token] for token in text] 

        # split into training and validation text
        training_position = int(Prepare.TRAING_RATIO * len(text))
        tr_text_tokens = self.text_tokens[:training_position]
        val_text_tokens = self.text_tokens[training_position:]

        tr_set = TextDataset(text_token_ids=tr_text_tokens, T=T)
        val_set = TextDataset(text_token_ids=val_text_tokens, T=T)
        
        self.tr_loader = DataLoader(tr_set,  
            batch_size=self.B, 
            shuffle=True, 
            drop_last=True,
            pin_memory=True,
            num_workers=4,)
        self.val_loader = DataLoader(val_set, 
            batch_size=self.B,
            shuffle=True, 
            drop_last=True,
            pin_memory=True,
            num_workers=4,)

    def tr_dl(self):
        return self.tr_loader
    def val_dl(self):
        return self.val_loader
    def vocab_size(self) -> int:
        return self.V