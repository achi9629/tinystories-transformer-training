import torch # type: ignore
from builtins import len # type: ignore


def get_optim(config, model):
    weight_decay = config.modes[config.Global.mode].optimizer.weight_decay
    lr = config.modes[config.Global.mode].optimizer.lr
    betas = config.modes[config.Global.mode].optimizer.betas
    
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if len(param.shape) == 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
            
    optim_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0}
    ]

    if config.modes[config.Global.mode].optimizer.optim == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=1e-8)
    elif config.modes[config.Global.mode].optimizer.optim == 'AdamW':
        optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas)
    
    return optimizer