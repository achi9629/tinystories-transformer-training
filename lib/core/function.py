
import torch, time # type: ignore
import numpy as np
from tqdm import tqdm # type: ignore
import matplotlib.pyplot as plt # type: ignore

def one_batch_sanity_check(model, train_loader, optimizer, categorical_loss, max_tokens, vocab_size, pad_id, logger, device):
    batched = next(iter(train_loader))
    model.train()
    tokens_seen, step = 0, 0
    loss_track, lr_track = [], []

    pbar = tqdm(total=max_tokens, desc="1-batch sanity")
    
    while tokens_seen < max_tokens:
        start_time = time.time()
        optimizer.zero_grad()
        x, target, key_padding_mask = batched["input_ids"], batched["target_ids"], batched["key_padding_mask"]
        
        # Forward pass (assumes model returns logits [B, T, V])
        logits = model(x.to(device), key_padding_mask)
        
        #     # Reshape for CrossEntropyLoss: [B, V, T] vs [B, T]
        loss = categorical_loss(logits.view(-1, vocab_size), target.view(-1).to(device))
        
        # Backward pass
        loss.backward()
        
        # Step optimizer and scheduler
        optimizer.step()
        lr_track.append(optimizer.param_groups[0]['lr'])
        loss_track.append(round(loss.item(), 3))
        
        step_tokens = (target != pad_id).sum().item()
        tokens_seen += step_tokens
        step+=1
        pbar.update(step_tokens)
        pbar.set_postfix(loss=f"{np.mean(loss_track):.4f}")
        
        logger.log(
                    step=step,
                    train_loss=round(float(loss.item()), 4),
                    tokens_seen=tokens_seen,
                    step_tokens=step_tokens,
                    lr=optimizer.param_groups[0]["lr"],
                    time_per_step=round((time.time() - start_time), 4)
            )
    pbar.close()

def overfit_sanity_200_sample(config, model, train_loader, optimizer, scheduler, categorical_loss, max_tokens, vocab_size, pad_id, logger, device):
    model.train()
    tokens_seen, step = 0, 0
    loss_track, lr_track = [], []
    pbar = tqdm(total=max_tokens, desc="200-sample overfit test")
    
    while tokens_seen < max_tokens:
        for batched in train_loader:
            start_time = time.time()
            optimizer.zero_grad()
            x, target, key_padding_mask = batched["input_ids"], batched["target_ids"], batched["key_padding_mask"]

            # Forward pass (assumes model returns logits [B, T, V])
            logits = model(x.to(device), key_padding_mask)

            # Reshape for CrossEntropyLoss: [B, V, T] vs [B, T]
            loss = categorical_loss(logits.view(-1, vocab_size), target.view(-1).to(device))

            # Backward pass
            loss.backward()

            # Gradient Clipping (max_norm = 1.0)
            if config.modes[config.Global.mode].optimizer.clip_grad:
                max_norm = config.modes[config.Global.mode].optimizer.clip_norm
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            
            # Step optimizer and scheduler
            optimizer.step()
            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]
            lr_track.append(lr)
            loss_track.append(round(loss.item(), 3))
            
            step_tokens = (target != pad_id).sum().item()
            tokens_seen += step_tokens
            step+=1
            pbar.update(step_tokens)
            pbar.set_postfix(loss=f"{np.mean(loss_track):.4f}")
            
            logger.log(
                        step=step,
                        train_loss=round(float(loss.item()), 4),
                        tokens_seen=tokens_seen,
                        step_tokens=step_tokens,
                        lr=lr,
                        time_per_step=round((time.time() - start_time), 4)
            )
            
            if tokens_seen >= max_tokens:
                break

def evaluate(model, valid_loader, categorical_loss, vocab_size, pad_id, device):
    model.eval()
    losses = []
    total_loss = 0.0
    total_tokens = 0.0
    with torch.no_grad():
        for batched in valid_loader:
            x, target, key_padding_mask = batched["input_ids"], batched["target_ids"], batched["key_padding_mask"]
            
            # Forward pass (assumes model returns logits [B, T, V])
            logits = model(x.to(device), key_padding_mask)
            
            # Reshape for CrossEntropyLoss: [B, V, T] vs [B, T]
            loss = categorical_loss(logits.view(-1, vocab_size), target.view(-1).to(device))
            
            losses.append(loss.item())
            
            tokens = (target != pad_id).sum().item()
            total_loss += loss.item() * tokens
            total_tokens += tokens
            
    model.train()
    return total_loss/total_tokens
            

def training_loop(config, model, train_loader, valid_loader, optimizer, scheduler, categorical_loss, max_tokens, vocab_size, pad_id, logger, device):
    model.train()
    tokens_seen, step = 0, 0
    loss_track, lr_track, val_track = [], [], []
    start_time = time.time()
    
    pbar = tqdm(total=max_tokens, desc="full training")
    eval_every_tokens = config.modes[config.Global.mode].evaluation.eval_every_tokens
    
    while tokens_seen < max_tokens:
        for batched in train_loader:
            start_time = time.time()

            # optimizer zero grad
            optimizer.zero_grad()
            x, target, key_padding_mask = batched["input_ids"], batched["target_ids"], batched["key_padding_mask"]

            # Forward pass (assumes model returns logits [B, T, V])
            logits = model(x.to(device), key_padding_mask)

            # Reshape for CrossEntropyLoss: [B, V, T] vs [B, T]
            loss = categorical_loss(logits.view(-1, vocab_size), target.view(-1).to(device))

            # Backward pass
            loss.backward()

            # Gradient Clipping (max_norm = 1.0)
            if config.modes[config.Global.mode].optimizer.clip_grad:
                max_norm = config.modes[config.Global.mode].optimizer.clip_norm
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

            # Step optimizer and scheduler
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            step_tokens = (target != pad_id).sum().item()
            tokens_seen += step_tokens
            step += 1

            # ---- LOG TRAIN ----
            lr = optimizer.param_groups[0]["lr"]
            lr_track.append(lr)
            loss_track.append(round(loss.item(), 3))

            # ---- PERIODIC VALIDATION ----
            if (eval_every_tokens is not None and tokens_seen % eval_every_tokens < step_tokens):
                val_loss = evaluate(model, valid_loader, categorical_loss, vocab_size, pad_id, device)
                val_track.append(val_loss)
#                 print(f"[STEP {step}] "f"TOKENS {tokens_seen/1e6:.2f}M | "f"train {loss.item():.3f} | "f"valid {val_loss:.3f} | "f"lr {lr:.2e}")
            else:
                val_loss = None

#                 print(f"[STEP {step}] "f"TOKENS {tokens_seen/1e6:.2f}M | "f"train {loss.item():.3f} | "f"lr {lr:.2e}")

            pbar.update(step_tokens)
            pbar.set_postfix(loss=f"{np.mean(loss_track):.4f}")
            logger.log(
                        step=step,
                        train_loss=round(float(loss.item()), 4),
                        valid_loss=round(float(val_loss), 4) if val_loss is not None else None,
                        tokens_seen=tokens_seen,
                        step_tokens=step_tokens,
                        lr=lr,
                        time_per_step=round((time.time() - start_time), 4)
            )

            if tokens_seen >= max_tokens:
                break

# spm.SentencePieceTrainer.train(input='./data/tokenizer_train_10k.txt',model_prefix='tinystories_bpe',vocab_size=8000,model_type='bpe',pad_id=0,unk_id=1,bos_id=2,eos_id=3,character_coverage=1.0)