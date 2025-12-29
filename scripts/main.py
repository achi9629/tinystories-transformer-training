import sys
root = '/pfs/rdi/cei/home/acsingh/Research/Kaggle/Prep/NLP/GPT-1/'
sys.path.append(root)

import torch, os, time # type: ignore
import numpy as np
import torch.nn as nn # type: ignore
from tqdm import tqdm
import sentencepiece as spm # type: ignore
from torch.utils.data import DataLoader # type: ignore

from lib.config import config
from lib.utils.util import set_seed
from lib.plot.plot import plot_training
from lib.utils.logging import StepLogger
from lib.utils.optimizer import get_optim
from lib.utils.scheduler import get_lr_scheduler
from lib.model.decoder import TransformerDecoder
from lib.dataloader.dataloader import TinyStoriesDataset
from lib.core.function import one_batch_sanity_check, overfit_sanity_200_sample, training_loop

def update_config(cfg, args):
    cfg.defrost()
    cfg.merge_from_file(args)
    cfg.freeze()
cfg_path = os.path.join(root, "./config/train.yaml")
update_config(config, cfg_path)

def main_1_batch():
    set_seed(config.Global.seed)
    
    vocab_size = config.Global.vocab_size
    vocab_model_type = config.Global.vocab_model_type
    model_prefix = config.Global.model_prefix
    max_length=config.Global.max_length
    mode = config.Global.mode
    batch_size = config.modes[mode].batch_size
    max_tokens = config.token_budgets[mode]
    train_text_path = os.path.join(root, config.data.train)
    exp_dir = os.path.join(config.Global.exp_dir, config.Global.exp_name)
    
    
    logger = StepLogger(log_dir=os.path.join(root, exp_dir, "logs"), run_name=mode)  # '1_batch', '200_sample', 'full_training'

    if not os.path.exists(model_prefix + ".model"):
        spm.SentencePieceTrainer.train(input=train_text_path, model_prefix=model_prefix, vocab_size=vocab_size,
                                       model_type=vocab_model_type, pad_id=0, unk_id=1, bos_id=2, eos_id=3, character_coverage=1.0
                                    )

    sp = spm.SentencePieceProcessor()
    sp.load(model_prefix + ".model")
    pad_id = sp.pad_id()

    train_dataset = TinyStoriesDataset(sp, train_text_path, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=config.modes[mode].shuffle)
    print(len(train_loader))

    device = 'cuda:' + str(config.Global.device) if torch.cuda.is_available() else "cpu"
    model = TransformerDecoder(config).to(device)
    categorical_loss = nn.CrossEntropyLoss(ignore_index=pad_id).to(device)

    optimizer = get_optim(config, model)

    one_batch_sanity_check(model, train_loader, optimizer, categorical_loss, max_tokens, vocab_size, pad_id, logger, device)
    plot_training(
    log_path=os.path.join(root, exp_dir, "logs", mode + '.jsonl'),
    smooth_window=1  # try 1, 10, 50
    )
    os.path.join(root, exp_dir, "logs", mode + '.jsonl')

def main_200_sample():
    set_seed(config.Global.seed)
    
    vocab_size = config.Global.vocab_size
    vocab_model_type = config.Global.vocab_model_type
    model_prefix = config.Global.model_prefix
    max_length=config.Global.max_length
    mode = config.Global.mode
    batch_size = config.modes[mode].batch_size
    max_tokens = config.token_budgets[mode]
    exp_dir = os.path.join(config.Global.exp_dir, config.Global.exp_name)
    train_text_path = os.path.join(root, config.data.train)
    sample_text_path = os.path.join(root, config.data.sample)
    
    logger = StepLogger(log_dir=os.path.join(root, exp_dir, "logs"), run_name=mode)  # '1_batch', '200_sample', 'full_training'

    if not os.path.exists(model_prefix + ".model"):
        spm.SentencePieceTrainer.train(
                                        input=train_text_path,
                                        model_prefix=model_prefix,
                                        vocab_size=vocab_size,
                                        model_type=vocab_model_type,
                                        pad_id=0,
                                        unk_id=1,
                                        bos_id=2,
                                        eos_id=3,
                                        character_coverage=1.0
                                    )

    sp = spm.SentencePieceProcessor()
    sp.load(model_prefix + ".model")
    pad_id = sp.pad_id()

    train_dataset = TinyStoriesDataset(sp, sample_text_path, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=config.modes[mode].shuffle)
    print(len(train_loader))
    
    device = 'cuda:' + str(config.Global.device) if torch.cuda.is_available() else "cpu"
    model = TransformerDecoder(config).to(device)
    categorical_loss = nn.CrossEntropyLoss(ignore_index=pad_id).to(device)
    
    optimizer = get_optim(config, model)
    scheduler = get_lr_scheduler(config, optimizer, batch_size, mode, max_length, max_tokens) if config.modes[mode].scheduler.enabled else None
    
    overfit_sanity_200_sample(config, model, train_loader, optimizer, scheduler, categorical_loss, max_tokens, vocab_size, pad_id, logger, device)
        
    plot_training(
    log_path=os.path.join(root, exp_dir, "logs", mode + '.jsonl'),
    smooth_window=1  # try 1, 10, 50
    )
    os.path.join(root, exp_dir, "logs", mode + '.jsonl')

def main_full_training():
    vocab_size = config.Global.vocab_size
    vocab_model_type = config.Global.vocab_model_type
    model_prefix = config.Global.model_prefix
    max_length=config.Global.max_length
    mode = config.Global.mode
    batch_size = config.modes[mode].batch_size
    max_tokens = config.token_budgets[mode]

    exp_dir = os.path.join(config.Global.exp_dir, config.Global.exp_name)
    logger = StepLogger(log_dir=os.path.join(root, exp_dir, "logs"), run_name=mode)  # '1_batch', '200_sample', 'full_training'


    train_text_path = os.path.join(root, config.data.train)
    valid_text_path = os.path.join(root, config.data.valid)

    set_seed(config.Global.seed)
    if not os.path.exists(model_prefix + ".model"):
        spm.SentencePieceTrainer.train(
                                        input=train_text_path,
                                        model_prefix=model_prefix,
                                        vocab_size=vocab_size,
                                        model_type=vocab_model_type,
                                        pad_id=0,
                                        unk_id=1,
                                        bos_id=2,
                                        eos_id=3,
                                        character_coverage=1.0
                                    )

    sp = spm.SentencePieceProcessor()
    sp.load(model_prefix + ".model")
    pad_id = sp.pad_id()

    train_dataset = TinyStoriesDataset(sp, train_text_path, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=config.modes[mode].shuffle)
    valid_dataset = TinyStoriesDataset(sp, valid_text_path, max_length)
    valid_loader = DataLoader(valid_dataset, batch_size=config.modes[mode].val_batch_size, shuffle=False)
    print(len(train_loader), len(valid_loader))
        
    device = 'cuda:' + str(config.Global.device) if torch.cuda.is_available() else "cpu"
    model = TransformerDecoder(config).to(device)
    categorical_loss = nn.CrossEntropyLoss(ignore_index=pad_id).to(device)
    
    optimizer = get_optim(config, model)
    scheduler = get_lr_scheduler(config, optimizer, batch_size, mode, max_length, max_tokens) if config.modes[mode].scheduler.enabled else None
    print('Scheduler status: ', config.modes[mode].scheduler.enabled, config.modes[mode].scheduler.warmup_fraction)
    print('Clipping status: ', config.modes[mode].optimizer.clip_grad)
    print('Optimizer: ', config.modes[mode].optimizer.optim )

    if mode=='full_training':
        start_time = time.time()
        training_loop(config, model, train_loader, valid_loader, optimizer, scheduler, categorical_loss, max_tokens, vocab_size, pad_id, logger, device)
        total_time = (time.time() - start_time) / 60
        print(f"\nTraining finished: {max_tokens/1e6:.2f}M tokens in {total_time:.1f} min")
        
if __name__ == "__main__":
    if config.Global.mode == 'one_batch':
        main_1_batch()
    elif config.Global.mode == 'two_hundred_sample':
        main_200_sample()
    elif config.Global.mode == 'full_training':
        main_full_training()