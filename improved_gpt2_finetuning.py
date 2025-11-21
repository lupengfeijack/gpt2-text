"""
改进的GPT-2对话摘要微调算法
结合read.txt要求，保留GPT-2预训练模型，优化微调算法以达到更好的ROUGE分数
"""

import math
import inspect
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import os
import csv
import time
import pickle
from contextlib import nullcontext
from tqdm import tqdm
import random

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """
    
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # 如果有past_kv，则拼接
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)  # 在序列维度拼接
            v = torch.cat([past_v, v], dim=2)
        
        # 如果需要cache，保存当前的k, v
        present_kv = (k, v) if use_cache else None
        
        # 更新T为完整的序列长度
        T_full = k.size(2)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T_full] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y, present_kv

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_key_values=None, use_cache=False):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        
        # 计算position IDs
        if past_key_values is None:
            pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        else:
            # 如果使用cache，position从past的长度开始
            past_length = past_key_values[0][0].size(2) if past_key_values is not None else 0
            pos = torch.arange(past_length, past_length + t, dtype=torch.long, device=device)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # 通过所有block，收集KV cache
        present_key_values = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, present_kv = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                present_key_values.append(present_kv)
        
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        if use_cache:
            return logits, loss, present_key_values
        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_token_id=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        
        Args:
            idx: 输入序列 (b, t)
            max_new_tokens: 最大生成token数
            temperature: 采样温度
            top_k: top-k采样
            eos_token_id: 结束token ID，遇到时提前停止（可以是单个ID或ID列表）
        """
        # 将eos_token_id转换为列表
        if eos_token_id is not None:
            if isinstance(eos_token_id, int):
                eos_token_id = [eos_token_id]
            eos_token_id = set(eos_token_id)
        
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            
            # 检查是否生成了结束token
            if eos_token_id is not None:
                # 检查batch中所有序列是否都遇到了结束token
                if idx_next[0, 0].item() in eos_token_id:
                    break

        return idx
    
    @torch.no_grad()
    def generate_with_kv_cache(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_token_id=None):
        """
        使用KV cache加速的生成方法
        
        KV cache原理：
        - 在自回归生成中，每一步只需要计算新token的attention
        - 可以缓存之前所有token的key和value，避免重复计算
        - 显著加速生成过程，特别是长序列生成
        """
        # 将eos_token_id转换为列表
        if eos_token_id is not None:
            if isinstance(eos_token_id, int):
                eos_token_id = [eos_token_id]
            eos_token_id = set(eos_token_id)
        
        past_key_values = None
        
        for _ in range(max_new_tokens):
            # forward the model to get the logits for the index in the sequence
            logits, _, present_key_values = self(idx, past_key_values=past_key_values, use_cache=True)
            
            # 更新past_key_values用于下一次迭代
            past_key_values = present_key_values
            
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            
            # 检查是否生成了结束token
            if eos_token_id is not None:
                if idx_next[0, 0].item() in eos_token_id:
                    break

        return idx


# 改进的配置类 - 针对对话摘要任务优化
class ImprovedConfig:
    """
    改进的配置类：包含优化的参数以提高ROUGE分数
    """
    
    # 数据集配置
    dataset_path = '/kaggle/working/data/samsum'  # 原始数据集路径
    dataset = 'samsum'          # 数据集名称（处理后的数据会保存在data/{dataset}/目录）
    
    # 特殊token定义（用于分隔对话和摘要）
    dialogue_start = "\n\n### DIALOGUE:\n"  # 对话开始标记
    summary_start = "\n\n### SUMMARY:\n"     # 摘要开始标记
    summary_end = ""            # 摘要结束标记（GPT-2的EOS token）
    
    # 训练配置（改进的参数）
    # 使用较小的模型以适应P100显存限制（参数小于400M）
    init_from = 'gpt2'          # 使用原始gpt2模型（124M参数，符合小于400M的要求）
    
    # 批次配置（优化以适应P100显存限制）
    batch_size = 1              # 每个GPU的批次大小（micro-batch size，减小以适应P100显存）
    gradient_accumulation_steps = 128  # 梯度累积步数，有效批次 = batch_size * gradient_accumulation_steps
    block_size = 1024           # 上下文窗口大小（最大序列长度）
    
    # 训练步数（增加训练次数以提高性能）
    max_iters = 1000            # 总训练迭代次数（增加以获得更好结果）
    
    # 优化器配置（针对摘要任务优化）
    learning_rate = 5e-5        # 学习率（微调时使用较小的学习率，但比原版略高）
    weight_decay = 0.1          # 权重衰减系数
    beta1 = 0.9                 # Adam的beta1参数
    beta2 = 0.999               # Adam的beta2参数（提高以减少震荡）
    grad_clip = 1.0             # 梯度裁剪阈值（0.0表示不裁剪）
    
    # 学习率调度（使用学习率衰减以获得更好的收敛）
    decay_lr = True             # 使用学习率衰减（微调时通常用常数学习率，但这里尝试衰减）
    warmup_iters = 100          # 学习率预热步数（减少以更快进入训练）
    lr_decay_iters = 1000       # 学习率衰减的总步数
    min_lr = 1e-6               # 最小学习率
    
    # 模型配置（使用较小的模型以适应P100显存限制）
    n_layer = 12                # Transformer层数（使用原始gpt2模型的配置）
    n_head = 12                 # 注意力头数
    n_embd = 768                # 嵌入维度
    dropout = 0.1               # Dropout率（微调时使用0.1以防止过拟合）
    bias = True                 # LayerNorm和Linear层是否使用bias（原始gpt2使用bias）
    
    # I/O配置
    out_dir = 'out-improved-summarization' # checkpoint保存目录
    eval_interval = 50          # 每多少步评估一次（增加评估频率以更好地监控）
    log_interval = 10           # 每多少步打印日志
    eval_iters = 50             # 评估时的迭代次数
    eval_only = False           # 是否只评估不训练
    always_save_checkpoint = True  # 每次评估都保存checkpoint以保留最佳模型
    
    # ROUGE评估配置（训练过程中）
    eval_rouge_during_training = True  # 是否在训练时评估ROUGE分数
    rouge_eval_samples = 20      # 训练时ROUGE评估的样本数（增加以更准确评估）
    
    # wandb日志配置（可选）
    wandb_log = False           # 是否启用wandb日志
    wandb_project = 'owt'       # wandb项目名
    wandb_run_name = 'gpt2'     # wandb运行名称
    
    # 系统配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 训练设备
    dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
    compile = True              # 使用PyTorch 2.0编译以提高性能（如果支持）
    backend = 'nccl'            # DDP后端（'nccl'用于GPU，'gloo'用于CPU）
    
    # 测试/生成配置
    num_test_samples = 50       # 测试时评估的样本数量
    max_new_tokens = 150        # 生成时的最大token数（增加以生成更完整的摘要）
    temperature = 0.7           # 生成温度（降低以获得更确定的输出）
    top_k = 50                  # Top-K采样（减少以获得更聚焦的输出）


def get_batch(split, data_dir):
    """获取批次数据"""
    # We reuse the same random iterator for shuffling based on epoch and 
    # starting index
    filename = os.path.join(data_dir, f'{split}.pkl')
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    
    ix = torch.randint(len(data), (config.batch_size,))
    x = torch.stack([data[i] for i in ix])
    y = torch.stack([data[i][1:] for i in ix])  # targets are shifted by one
    x, y = x.to(config.device), y.to(config.device)
    return x, y


def extract_summary(generated_text, prompt, enc):
    """从生成的文本中提取摘要"""
    # 解码prompt
    decoded_prompt = enc.decode(enc.encode(prompt))
    
    # 查找摘要部分
    if config.summary_start in generated_text:
        summary_start_pos = generated_text.find(config.summary_start) + len(config.summary_start)
        summary_part = generated_text[summary_start_pos:]
        
        # 如果有结束标记，截取到结束标记
        if config.summary_end and config.summary_end in summary_part:
            summary_part = summary_part[:summary_part.find(config.summary_end)]
        
        # 清理摘要
        summary_part = summary_part.strip()
        
        # 如果摘要中还有对话标记，截取到该标记前
        if config.dialogue_start in summary_part:
            summary_part = summary_part[:summary_part.find(config.dialogue_start)]
        
        return summary_part.strip()
    else:
        # 如果没有找到摘要标记，返回整个生成文本（可能生成失败）
        return generated_text


def calculate_rouge(reference_summary, generated_summary):
    """
    计算ROUGE分数
    
    参数:
        reference_summary: 参考摘要
        generated_summary: 生成的摘要
    
    返回:
        dict: 包含rouge1, rouge2, rougeL的字典，如果失败则返回None
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference_summary, generated_summary)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    except ImportError:
        return None


def estimate_loss(model, ctx, data_dir):
    """估计训练和验证损失"""
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = get_batch(split, data_dir)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_lr(it):
    """获取学习率（带预热和衰减）"""
    # 预热阶段
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    
    # 衰减阶段
    if it > config.lr_decay_iters:
        return config.min_lr
    
    # 计算衰减比例
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # cosine decay
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def evaluate_rouge_during_training(model, ctx, data_dir, num_samples=3):
    """
    在训练过程中评估ROUGE分数
    
    从验证集中随机选择几个样本，生成摘要并计算ROUGE分数
    这可以帮助我们实时监控模型的摘要质量
    
    参数:
        model: 模型
        ctx: autocast上下文
        data_dir: 数据目录（未使用，保留兼容性）
        num_samples: 评估的样本数量（默认3个，避免评估时间过长）
    
    返回:
        rouge_scores: 包含平均ROUGE分数的字典
    """
    model.eval()
    
    # 初始化tokenizer
    enc = tiktoken.get_encoding("gpt2")
    
    # 从验证集CSV文件中读取样本
    val_csv = os.path.join(config.dataset_path, 'validation.csv')
    if not os.path.exists(val_csv):
        print("  (跳过ROUGE评估：未找到验证集)")
        model.train()
        return None
    
    # 读取验证集
    dialogues = []
    summaries = []
    with open(val_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            dialogues.append(row['dialogue'])
            summaries.append(row['summary'])
    
    # 随机选择num_samples个样本
    import random
    indices = random.sample(range(len(dialogues)), min(num_samples, len(dialogues)))
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    # 获取特殊token ID
    eos_token_id = 50256  # GPT-2的EOS token ID
    
    # 临时保存原始max_new_tokens，训练时使用较少的tokens以加快速度
    original_max_new_tokens = config.max_new_tokens
    config.max_new_tokens = 100  # 训练时用较少的tokens
    
    for idx in tqdm(indices):
        dialogue = dialogues[idx]
        reference_summary = summaries[idx]
        
        # 构建prompt
        prompt = config.dialogue_start + dialogue + config.summary_start
        prompt_tokens = enc.encode(prompt, allowed_special={config.summary_end})
        
        # 如果prompt太长，跳过
        if len(prompt_tokens) > config.block_size - config.max_new_tokens:
            print(f"len(prompt_tokens) > config.block_size - config.max_new_tokens: {len(prompt_tokens)} > {config.block_size - config.max_new_tokens}")
            continue
        
        # 使用KV cache加速生成摘要（但训练时使用简单的generate方法）
        # 注意：训练时模型可能还没有完全训练好，所以使用简单的generate方法
        x = torch.tensor(prompt_tokens, dtype=torch.long, device=config.device)[None, ...]
        
        with ctx:
            y = model.generate(
                x,
                max_new_tokens=config.max_new_tokens,
                temperature=0.8,
                top_k=200,
                eos_token_id=eos_token_id
            )
        
        # 解码
        generated_tokens = y[0].tolist()
        generated_text = enc.decode(generated_tokens)
        
        # 提取摘要（使用公共函数）
        generated_summary = extract_summary(generated_text, prompt, enc)
        
        # 计算ROUGE分数（使用公共函数）
        if generated_summary:  # 确保生成了内容
            rouge_scores = calculate_rouge(reference_summary, generated_summary)
            if rouge_scores:
                rouge1_scores.append(rouge_scores['rouge1'])
                rouge2_scores.append(rouge_scores['rouge2'])
                rougeL_scores.append(rouge_scores['rougeL'])
    
    # 恢复原始max_new_tokens
    config.max_new_tokens = original_max_new_tokens
    
    # 计算平均ROUGE分数
    if rouge1_scores:
        avg_rouge_scores = {
            'rouge1': sum(rouge1_scores) / len(rouge1_scores),
            'rouge2': sum(rouge2_scores) / len(rouge2_scores),
            'rougeL': sum(rougeL_scores) / len(rougeL_scores)
        }
    else:
        avg_rouge_scores = {
            'rouge1': 0.0,
            'rouge2': 0.0,
            'rougeL': 0.0
        }
    
    model.train()
    return avg_rouge_scores


def train():
    """训练主函数 - 改进版本"""
    print("\n" + "=" * 80)
    print("开始改进的训练...")
    print("=" * 80)
    
    # 设置随机种子
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # 创建输出目录
    os.makedirs(config.out_dir, exist_ok=True)
    
    # 设置设备和精度
    device_type = 'cuda' if 'cuda' in config.device else 'cpu'
    ptdtype = {
        'float32': torch.float32,
        'bfloat16': torch.bfloat16,
        'float16': torch.float16
    }[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(
        device_type=device_type, dtype=ptdtype
    )
    
    # 数据目录
    data_dir = os.path.join('data', config.dataset)
    
    # 加载词表信息
    meta_path = os.path.join(data_dir, 'meta.pkl')
    meta_vocab_size = None
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta['vocab_size']
        print(f"从 {meta_path} 加载词表大小: {meta_vocab_size}")
    
    # 初始化模型
    print(f"\n模型初始化方式: {config.init_from}")
    model_args = dict(
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_embd=config.n_embd,
        block_size=config.block_size,
        bias=config.bias,
        vocab_size=None,
        dropout=config.dropout
    )
    
    if config.init_from == 'scratch':
        # 从头训练
        print("从头开始训练新模型")
        model_args['vocab_size'] = meta_vocab_size if meta_vocab_size else 50304
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        iter_num = 0
        best_val_loss = 1e9
        best_acc = 0
        
    elif config.init_from == 'resume':
        # 从checkpoint恢复
        print(f"从 {config.out_dir} 恢复训练")
        ckpt_path = os.path.join(config.out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, map_location=config.device)
        checkpoint_model_args = checkpoint['model_args']
        
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = checkpoint_model_args[k]
        
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        
        state_dict = checkpoint['model']
        unwanted_prefix = '_orig_mod.'
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        
        model.load_state_dict(state_dict)
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']
        best_acc = checkpoint['best_acc']
        
    elif config.init_from.startswith('gpt2'):
        # 从预训练GPT-2加载（改进：使用更大的模型）
        print(f"从OpenAI GPT-2加载: {config.init_from}")
        override_args = dict(dropout=config.dropout)
        model = GPT.from_pretrained(config.init_from, override_args)
        
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = getattr(model.config, k)
        
        iter_num = 0
        best_val_loss = 1e9
        best_acc = 0
    
    # 调整block_size（如果需要）
    if config.block_size < model.config.block_size:
        model.crop_block_size(config.block_size)
        model_args['block_size'] = config.block_size
    
    model.to(config.device)
    
    # 初始化优化器
    optimizer = model.configure_optimizers(
        config.weight_decay,
        config.learning_rate,
        (config.beta1, config.beta2),
        device_type
    )
    
    if config.init_from == 'resume' and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    checkpoint = None  # 释放内存
    
    # 编译模型（可选，PyTorch 2.0+）- 改进：使用编译加速
    if config.compile:
        print("编译模型（首次会比较慢）...")
        unoptimized_model = model
        model = torch.compile(model)
    
    # 初始化GradScaler（用于混合精度训练）
    scaler = torch.cuda.amp.GradScaler(enabled=(config.dtype == 'float16'))
    
    # 训练循环
    print("\n开始训练循环...")
    print(f"总迭代次数: {config.max_iters}")
    print(f"批次大小: {config.batch_size}")
    print(f"梯度累积步数: {config.gradient_accumulation_steps}")
    print(f"有效批次大小: {config.batch_size * config.gradient_accumulation_steps}")
    print("-" * 80)
    
    X, Y = get_batch('train', data_dir)
    t0 = time.time()
    local_iter_num = 0
    raw_model = model
    running_mfu = -1.0
    
    while True:
        # 设置学习率
        lr = get_lr(iter_num) if config.decay_lr else config.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 评估和保存checkpoint
        if iter_num % config.eval_interval == 0:
            losses = estimate_loss(model, ctx, data_dir)
            print(f"\nStep {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            
            # 计算ROUGE分数（从第一次评估后开始，避免初始化时模型输出不稳定）
            if config.eval_rouge_during_training:
                print("  评估ROUGE分数...")
                rouge_scores = evaluate_rouge_during_training(
                    model, ctx, data_dir, num_samples=config.rouge_eval_samples
                )
                if rouge_scores:
                    print(f"  ROUGE-1: {rouge_scores['rouge1']:.4f}, "
                          f"ROUGE-2: {rouge_scores['rouge2']:.4f}, "
                          f"ROUGE-L: {rouge_scores['rougeL']:.4f}")
            
            # 保存checkpoint（改进：使用ROUGE分数作为保存标准）
            if rouge_scores and (rouge_scores['rouge1'] + rouge_scores['rouge2'] + rouge_scores['rougeL'])/3 > best_acc:
                best_val_loss = losses['val']
                best_acc = (rouge_scores['rouge1'] + rouge_scores['rouge2'] + rouge_scores['rougeL'])/3 
                if iter_num > 0:
                    checkpoint = {
                        'model': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'best_acc': best_acc,
                        'config': vars(config),
                    }
                    print(f"  保存最佳checkpoint到 {config.out_dir}")
                    torch.save(checkpoint, os.path.join(config.out_dir, 'ckpt.pt'))
        
        if iter_num == 0 and config.eval_only:
            break
        
        # 前向-反向传播（带梯度累积）
        for micro_step in range(config.gradient_accumulation_steps):
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / config.gradient_accumulation_steps
            
            # 异步预取下一个batch
            X, Y = get_batch('train', data_dir)
            
            # 反向传播
            scaler.scale(loss).backward()
        
        # 梯度裁剪
        if config.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # 更新参数
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        
        # 记录日志
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % config.log_interval == 0 and local_iter_num > 0:
            mfu = raw_model.estimate_mfu(config.gradient_accumulation_steps * 1, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
            print(f"iter {iter_num}: loss {loss.item():.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
        
        iter_num += 1
        local_iter_num += 1

        # 检查是否完成训练
        if iter_num > config.max_iters:
            print("\n训练完成！")
            break


def generate_summary(model, dialogue, max_new_tokens=150, temperature=0.7, top_k=50):
    """
    生成对话摘要的便捷函数
    """
    enc = tiktoken.get_encoding("gpt2")
    
    # 构建prompt
    prompt = config.dialogue_start + dialogue + config.summary_start
    prompt_tokens = enc.encode(prompt)
    
    # 转换为tensor
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=config.device)[None, ...]
    
    # 生成摘要
    model.eval()
    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )
    
    # 解码生成的文本
    generated_tokens = y[0].tolist()
    generated_text = enc.decode(generated_tokens)
    
    # 提取摘要部分
    if config.summary_start in generated_text:
        summary_start_pos = generated_text.find(config.summary_start) + len(config.summary_start)
        summary_part = generated_text[summary_start_pos:]
        
        # 截取到第一个换行或文档结束
        if '\n' in summary_part:
            summary_part = summary_part[:summary_part.find('\n')]
        
        return summary_part.strip()
    else:
        return generated_text


# 使用改进的配置
config = ImprovedConfig()

if __name__ == "__main__":
    train()