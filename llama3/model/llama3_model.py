import torch
from torch import nn

from common.generation import (
    generate_text_from_inputsample,
    generate_text_from_inputsample_with_sampling,
)
from common.load_meta_llama_weights import load_weights_into_llama
from common.rms_normalization import RMSNorm
from common.tokenization import text_to_token_ids, token_ids_to_text

from ..save_load_model.load_llama3_modelweights import download_llama3
from .llama3_tokenizer import Llama3Tokenizer
from .transformer_block import TransformerBlock

# Same as Llama2 Model Class
class Llama3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.context_length = cfg["context_length"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = RMSNorm(
            cfg["emb_dim"], eps=cfg.get("norm_eps", 1e-5), dtype=cfg["dtype"]
        )
        
        # Output Layer (also known as LM Head)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

    def forward(self, in_idx):
        # batch_size, seq_len = in_idx.shape
        if in_idx.shape[-1] > self.context_length:
            raise ValueError(
                f"Input exceeds the model's context length of {self.context_length} tokens."
            )
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds  # + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


LLAMA3_CONFIG_8B = {
    "vocab_size": 128_256,   # NEW: Larger vocabulary size
    "context_length": 8192,  # NEW: Larger context length
    "emb_dim": 4096,         # Embedding dimension
    "n_heads": 32,           # Number of attention heads
    "n_layers": 32,          # Number of layers
    "hidden_dim": 14_336,    # NEW: Larger size of the intermediate dimension in FeedForward
    "n_kv_groups": 8,        # NEW: Key-Value groups for grouped-query attention
    "rope_base": 500_000.0,  # NEW: The base in RoPE's "theta" was increased to 500_000
    "rope_freq": None,       # NEW: Additional configuration for adjusting the RoPE frequencies
    "dtype": torch.bfloat16  # Lower-precision dtype to reduce memory usage
}


def get_llama3_model() -> tuple[Llama3Model, Llama3Tokenizer]:
    tokenizer_file, _ = download_llama3()
    tokenizer = Llama3Tokenizer(str(tokenizer_file))
    if tokenizer.vocab_size != LLAMA3_CONFIG_8B["vocab_size"]:
        raise ValueError(
            f"Tokenizer vocabulary has {tokenizer.vocab_size} entries; "
            f"the model requires {LLAMA3_CONFIG_8B['vocab_size']}."
        )

    model = Llama3Model(LLAMA3_CONFIG_8B)
    return model, tokenizer


def get_llama3_model_using_weights(
    instructionfinetuned: bool = False,
) -> tuple[Llama3Model, Llama3Tokenizer]:
    tokenizer_file, weight_file = download_llama3(
        instructionfinetuned=instructionfinetuned
    )
    tokenizer = Llama3Tokenizer(str(tokenizer_file))
    if tokenizer.vocab_size != LLAMA3_CONFIG_8B["vocab_size"]:
        raise ValueError(
            f"Tokenizer vocabulary has {tokenizer.vocab_size} entries; "
            f"the model requires {LLAMA3_CONFIG_8B['vocab_size']}."
        )

    model = Llama3Model(LLAMA3_CONFIG_8B)
    load_weights_into_llama(model, LLAMA3_CONFIG_8B, weight_file)
    return model, tokenizer


def run_llama3_model(instructionfinetuned: bool = False) -> None:
    torch.manual_seed(123)
    model, tokenizer = get_llama3_model_using_weights(
        instructionfinetuned=instructionfinetuned
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params:,}")
    model.eval()
    start_context = "Every effort moves you"

    # Greedy decoding produces the same result for both runs.
    for _ in range(2):
        token_ids = generate_text_from_inputsample(
            model,
            text_to_token_ids(start_context, tokenizer),
            max_new_tokens=10,
            context_size=LLAMA3_CONFIG_8B["context_length"],
        )
        generated_text = token_ids_to_text(token_ids, tokenizer)
        print("Generated text:\n", generated_text)

    token_ids = generate_text_from_inputsample_with_sampling(
        model,
        text_to_token_ids(start_context, tokenizer),
        max_new_tokens=15,
        context_size=LLAMA3_CONFIG_8B["context_length"],
        temperature=0.5,
        top_k=25,
        # Base stops at <|end_of_text|>; instruct ends its reply with <|eot_id|>, so stopping on EOS would run to max_new_tokens.
        eos_id=tokenizer.eot_id if instructionfinetuned else tokenizer.eos_id,
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    print("Generated text with sampling:\n", generated_text)