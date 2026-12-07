from common.feedforward_swiglu import FeedForward
from common.grouped_query_attention import GroupedQueryAttention
from common.rms_normalization import RMSNorm
from common.rope import RotaryEmbedding
from common.transformer_block import TransformerBlock as SharedTransformerBlock

# Same as the LLaMA 2 block, except attention is grouped-query instead of multi-head.
class TransformerBlock(SharedTransformerBlock):
    def __init__(self, cfg):
        emb_dim = cfg["emb_dim"]
        num_heads = cfg["n_heads"]
        if emb_dim <= 0 or num_heads <= 0 or emb_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be positive and divisible by a positive number of heads.")

        # Create components for the transformer block: attention, feed-forward network, and layer norms.
        rope = RotaryEmbedding(
            head_dim=emb_dim // num_heads,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
        )

        attention = GroupedQueryAttention(
            dim_in=emb_dim,
            dim_out=emb_dim,
            num_heads=num_heads,
            num_kv_groups=cfg["n_kv_groups"],
            dtype=cfg["dtype"],
            rope=rope,
        )

        norm_eps = cfg.get("norm_eps", 1e-5)

        # Initialize the shared transformer block with the specified components.
        super().__init__(
            attention=attention,
            ff=FeedForward(cfg),
            norm1=RMSNorm(emb_dim, eps=norm_eps, dtype=cfg["dtype"]),
            norm2=RMSNorm(emb_dim, eps=norm_eps, dtype=cfg["dtype"]),
            drop_rate=0.0,
        )