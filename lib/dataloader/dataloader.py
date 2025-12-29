from builtins import len # type: ignore
import torch # type: ignore
from torch.utils.data import Dataset # type: ignore

from lib.utils.util import read_stories_with_delimiter

class TinyStoriesDataset(Dataset):
    def __init__(self, sp, tokenizer_path,  max_length=256):
        
        self.max_length = max_length
        self.sp = sp
        
        self.stories = read_stories_with_delimiter(tokenizer_path)
        
    def __len__(self):
        return len(self.stories)
        
    def __getitem__(self, idx):
        s = self.stories[idx]
        ids = self.sp.encode(s, out_type=int)
        ids = ids[:self.max_length-2]
        tokens = [self.sp.bos_id()] + ids + [self.sp.eos_id()]
        pad_len = self.max_length - len(tokens)
        tokens = tokens + [self.sp.pad_id()] * pad_len
        valid_len = len(tokens) - pad_len
        key_padding_mask = [False] * valid_len + [True] * pad_len
        
        input_ids  = tokens[:-1]
        target_ids = tokens[1:]
        key_padding_mask_ids = key_padding_mask[:-1]
        
        return  {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "target_ids": torch.tensor(target_ids, dtype=torch.long),
                "key_padding_mask": torch.tensor(key_padding_mask_ids, dtype=torch.bool),
                }