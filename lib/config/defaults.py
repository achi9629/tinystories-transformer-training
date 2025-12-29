# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# Modified by Ke Sun (sunk@mail.ustc.edu.cn), Tianheng Cheng(tianhengcheng@gmail.com)
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from yacs.config import CfgNode as CN # type: ignore

_C = CN()

_C.Global=CN()
_C.Global.max_length=0
_C.Global.vocab_size=0
_C.Global.device=0
_C.Global.vocab_model_type=''
_C.Global.model_prefix=''
_C.Global.seed=0
_C.Global.mode=''
_C.Global.exp_dir=''
_C.Global.exp_name=''
_C.Global.exp_description=''

_C.token_budgets=CN()
_C.token_budgets.one_batch=0
_C.token_budgets.two_hundred_sample=0
_C.token_budgets.full_training=0

_C.model=CN()
_C.model.d_model=0
_C.model.d_ff=0
_C.model.num_heads=0
_C.model.dropout=0.0
_C.model.layers=0
_C.model.activation=''

_C.data=CN()
_C.data.train=''
_C.data.valid=''
_C.data.sample=''

_C.modes=CN()

_C.modes.one_batch=CN()
_C.modes.one_batch.description=''
_C.modes.one_batch.dataset=''
_C.modes.one_batch.batch_size=0
_C.modes.one_batch.shuffle=False
_C.modes.one_batch.dropout=False

_C.modes.one_batch.optimizer=CN()
_C.modes.one_batch.optimizer.optim=''
_C.modes.one_batch.optimizer.lr=0.0
_C.modes.one_batch.optimizer.weight_decay=0.0
_C.modes.one_batch.optimizer.betas=[]
_C.modes.one_batch.optimizer.clip_grad=True

_C.modes.one_batch.scheduler=CN()
_C.modes.one_batch.scheduler.enabled=False
_C.modes.one_batch.scheduler.warmup_fraction=0.0

_C.modes.one_batch.evaluation=CN()
_C.modes.one_batch.evaluation.enabled=False

_C.modes.two_hundred_sample=CN()
_C.modes.two_hundred_sample.description=''
_C.modes.two_hundred_sample.dataset=''
_C.modes.two_hundred_sample.batch_size=0
_C.modes.two_hundred_sample.shuffle=False
_C.modes.two_hundred_sample.dropout=False

_C.modes.two_hundred_sample.optimizer=CN()
_C.modes.two_hundred_sample.optimizer.optim=''
_C.modes.two_hundred_sample.optimizer.lr=0.0
_C.modes.two_hundred_sample.optimizer.weight_decay=0.0
_C.modes.two_hundred_sample.optimizer.betas=[]
_C.modes.two_hundred_sample.optimizer.clip_grad=False
_C.modes.two_hundred_sample.optimizer.clip_norm=0.0

_C.modes.two_hundred_sample.scheduler=CN()
_C.modes.two_hundred_sample.scheduler.enabled=False
_C.modes.two_hundred_sample.scheduler.type=''
_C.modes.two_hundred_sample.scheduler.warmup_fraction=0.0


_C.modes.two_hundred_sample.evaluation=CN()
_C.modes.two_hundred_sample.evaluation.enabled=False

_C.modes.full_training=CN()
_C.modes.full_training.description=''
_C.modes.full_training.dataset=''
_C.modes.full_training.batch_size=0
_C.modes.full_training.val_batch_size=0
_C.modes.full_training.shuffle=False
_C.modes.full_training.dropout=False

_C.modes.full_training.optimizer=CN()
_C.modes.full_training.optimizer.optim=''
_C.modes.full_training.optimizer.lr=0.0
_C.modes.full_training.optimizer.weight_decay=0.0
_C.modes.full_training.optimizer.betas=[]
_C.modes.full_training.optimizer.clip_grad=True
_C.modes.full_training.optimizer.clip_norm=0.0

_C.modes.full_training.scheduler=CN()
_C.modes.full_training.scheduler.enabled=False
_C.modes.full_training.scheduler.type=''
_C.modes.full_training.scheduler.warmup_fraction=0.0

_C.modes.full_training.evaluation=CN()
_C.modes.full_training.evaluation.enabled=False
_C.modes.full_training.evaluation.eval_every_tokens=0
_C.modes.full_training.evaluation.validation_dataset=''

def update_config(cfg, args):
    cfg.defrost()
    cfg.merge_from_file(args.cfg)
    cfg.freeze()