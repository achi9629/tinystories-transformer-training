import argparse, random, torch # type: ignore
import numpy as np
from builtins import len, max, min, open, print, str, sum # type: ignore

from lib.config import config, update_config

def parse_args():
    parser = argparse.ArgumentParser(description='GPT-1 Training')
    parser.add_argument('--cfg', help='experiment configuration filename', required=True, type=str)
    args = parser.parse_args()
    update_config(config, args)
    return args

def write_stories_with_delimiter(stories, path, delimiter="<|endoftext|>"):
    with open(path, "w", encoding="utf-8") as f:
        for s in stories:
            f.write(s.strip() + "\n" + delimiter + "\n")
            
def read_stories_with_delimiter(path, delimiter="<|endoftext|>"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    stories = text.split(delimiter)
    stories = [s.strip() for s in stories if s.strip()]
    return stories

def encode_stories(sp, stories, data_type = 'train'):
        print('Before truncation:')
        tokens = [sp.encode(s, out_type=int) for s in (stories)]
        stats_tokens(tokens, data_type)
    
def stats_tokens(tokens, data_type):
    lengths = [len(s) for s in (tokens)]
    print('{} total stories: {}'.format(data_type, len(lengths)))
    print('{} min tokens: {}'.format(data_type, min(lengths)))
    print('{} max tokens: {}'.format(data_type, max(lengths)))
    print('{} avg tokens: {}'.format(data_type, sum(lengths) / len(lengths)))
    over_128 = sum(l > 128 for l in lengths)
    print('{} percent >128: {}\n'.format(data_type, 100 * over_128 / len(lengths)))
    
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For reproducibility (slower, but correct)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False