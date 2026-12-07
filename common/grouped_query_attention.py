import torch
from torch import nn

# Here we will go over implementation of Grouped Query Attention.

# Example: 16 query heads and 2 KV heads (num_kv_groups=2, group_size=8) in one transformer layer.
#
#             +------------ Group 1 ------------+  +------------ Group 2 ------------+
# Values      |              [V1]               |  |              [V2]               |
#             |               |                 |  |               |                 |
# Keys        |              [K1]               |  |              [K2]               |
#             |               |                 |  |               |                 |
#             | +---+---+---+-+-+---+---+---+   |  | +---+---+---+-+-+---+---+---+   |
#             | |   |   |   |   |   |   |   |   |  | |   |   |   |   |   |   |   |   |
# Queries     | Q1  Q2  Q3  Q4  Q5  Q6  Q7  Q8  |  | Q9  Q10 Q11 Q12 Q13 Q14 Q15 Q16 |
#             +---------------------------------+  +---------------------------------+
#
# Query heads 1-8 share K1/V1 and query heads 9-16 share K2/V2.


# dim_in = dmodel
# dim_out = desired output dimension. Normally set to dmodel.
class GroupedQueryAttention(nn.Module):
    def __init__(
            self,
            dim_in,
            dim_out,
            num_heads,
            num_kv_groups, # Number of key-value groups for grouped query attention.
            qkv_bias=False,
            debug=False,
            dtype = None,  # dtype setting to be able to instantiate the model with a lower precision later
            out_bias: bool = False,  # GPT-2 keeps this bias; LLaMA disables it.
            rope: nn.Module | None = None,
        ):

        super().__init__()
        assert (dim_out % num_heads == 0), "dim_out must be divisible by num_heads"
        assert (num_heads % num_kv_groups == 0), "num_heads must be divisible by num_kv_groups"

        self.debug = debug
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads  # Each head will output this many dimensions. Reduces the projection dimension to match the desired output dimension.

        ############################# NEW  #############################
        self.W_key = nn.Linear(dim_in, num_kv_groups * self.head_dim, bias=qkv_bias, dtype=dtype)
        self.W_value = nn.Linear(dim_in, num_kv_groups * self.head_dim, bias=qkv_bias, dtype=dtype)
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups
        ################################################################

        self.W_query = nn.Linear(dim_in, dim_out, bias=qkv_bias, dtype=dtype) #Wq
        # Add linear layer (Wo tensor) to combine head outputs and project back to the original output dimension.
        self.out_projection = nn.Linear(dim_out, dim_out, bias=out_bias, dtype=dtype)
        
        # We will use the mask through its forward method instead of storing and accessing it as self.mask. This lets us build the mask on the fly to reduce memory usage. 
        # self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))
        
        # Register optional RoPE as a child module so its cached buffers follow device moves.
        self.rope = rope

    # x - Input tensor of shape (batch_size, num_tokens, dmodel)
    def forward(self, x, mask=None):
        b, num_tokens, _dim_in = x.shape

        queries = self.W_query(x)  # Shape: (b, num_tokens, d_out)
        keys = self.W_key(x)       # Shape: (b, num_tokens, num_kv_groups * head_dim)
        values = self.W_value(x)   # Shape: (b, num_tokens, num_kv_groups * head_dim)

        if self.debug:
            print("Shape of keys, queries, values before reshaping:")
            print(f"keys.shape: {keys.shape}, queries.shape: {queries.shape}, values.shape: {values.shape}")
            print(f"\nkeys: {keys} \nqueries: {queries} \nvalues: {values}")

        # We reshape the keys, queries, values tensors to split them into multiple heads.
        # We implicitly split the matrix into num_heads attention heads.This allows us to compute attention for each head independently.
        # This is achieved through tensor reshaping and transposing operations.
        # Step 1: Tensor Reshaping.
        # After this view operation the shape of queries will be (b, num_tokens, dim_out) -> (b, num_tokens, num_heads, head_dim).
        # The shape of keys and values will be (b, num_tokens, num_kv_groups * head_dim) -> (b, num_tokens, num_kv_groups, head_dim).
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim)
        values = values.view(b, num_tokens, self.num_kv_groups, self.head_dim)

        if self.debug:
            print("Shape of keys, queries, values after reshaping:")
            print(f"keys.shape: {keys.shape}, queries.shape: {queries.shape}, values.shape: {values.shape}")
            print(f"\nkeys: {keys} \nqueries: {queries} \nvalues: {values}")

        # Step 2: Transpose keys, values, and queries
        keys = keys.transpose(1, 2)  # Shape: (b, num_kv_groups, num_tokens, head_dim)
        values = values.transpose(1, 2)  # Shape: (b, num_kv_groups, num_tokens, head_dim)
        queries = queries.transpose(1, 2)  # Shape: (b, num_heads, num_tokens, head_dim)

        if self.debug:
            print("Shape of keys, queries, values after transpose:")
            print(f"keys.shape: {keys.shape}, queries.shape: {queries.shape}, values.shape: {values.shape}")
            print(f"\nkeys: {keys} \nqueries: {queries} \nvalues: {values}")

        # Apply RoPE to Q and K after splitting into heads; V is not rotated.
        if self.rope is not None:
            queries = self.rope(queries)
            keys = self.rope(keys)

        ##################### NEW  #####################
        # Expand keys and values to match the number of heads
        # Shape: (b, num_heads, num_tokens, head_dim)

        keys = keys.repeat_interleave(self.group_size, dim=1)  # Shape: (b, num_heads, num_tokens, head_dim)
        values = values.repeat_interleave(self.group_size, dim=1)  # Shape: (b, num_heads, num_tokens, head_dim)
        # For example, before repeat_interleave along dim=1 (KV heads):
        #   [K1, K2]
        # After repeat_interleave (each KV head is repeated group_size times):
        #   [K1, K1, K2, K2]
        # If we used regular repeat instead of repeat_interleave, we'd get:
        #   [K1, K2, K1, K2]
        ################################################

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        # Shape: (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3) # Dot product for each head

        ##################### NEW #####################
        # Create mask on the fly
        if mask is None:
            mask = torch.triu(torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1)
        ################################################

        # Apply the causal mask to ensure that each position can only attend to previous positions (including itself)
        attn_scores.masked_fill_(mask, -torch.inf)

        attn_weights = torch.nn.functional.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        context_vector = (attn_weights @ values).transpose(1,2)

        # Reshape (flatten) back into the shape (b, num_tokens, dim_out).
        # Combines heads, where self.dim_out = self.num_heads * self.head_dim.
        context_vector = context_vector.contiguous().view(b, num_tokens, self.dim_out)

        # (Optional) This projection layer is not strictly necessary (because above we have reshaped the context vector) but is commonly used in practice.
        context_vector = self.out_projection(context_vector)

        return context_vector
