import torch

# Maps Meta's original consolidated.00.pth checkpoints (LLaMA 2 and LLaMA 3) onto our models.


# Copy values into the existing left tensor in place from right
def assign(left, right, tensor_name="unknown") -> None:
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch in tensor '{tensor_name}'. Left: {left.shape}, Right: {right.shape}")
    
    with torch.no_grad():
        if isinstance(right, torch.Tensor):
            left.copy_(right)
        else:
            left.copy_(torch.as_tensor(right, dtype=left.dtype, device=left.device))

# Similar to how we loaded weights with GPT2
def load_weights_into_llama(model, param_config, weights_file) :
    # Reject a configuration mismatch before reading the checkpoint or changing any weights.
    num_layers = len(model.trf_blocks)
    if param_config["n_layers"] != num_layers:
        raise ValueError(
            f"Layer count mismatch: config specifies {param_config['n_layers']}, "
            f"but the model has {num_layers} transformer blocks."
        )

    weights = torch.load(
        weights_file,
        map_location="cpu",  # Ensure weights are loaded on the CPU first
        weights_only=True)

    # Require every expected checkpoint layer, with no missing, extra, or skipped indices.
    checkpoint_layers = {
        name.split(".")[1] for name in weights if name.startswith("layers.")
    }
    expected_layers = {str(index) for index in range(num_layers)}
    if checkpoint_layers != expected_layers:
        raise ValueError(
            f"Checkpoint layers do not match the model's {num_layers} transformer blocks. "
            f"Missing indices: {sorted(expected_layers - checkpoint_layers)}; "
            f"unexpected indices: {sorted(checkpoint_layers - expected_layers)}."
        )

    # Load the token embedding weights into the model.
    assign(model.tok_emb.weight, weights["tok_embeddings.weight"])

    # Load the weights for each transformer block in the model.
    for l in range(num_layers):

        q_raw = weights[f"layers.{l}.attention.wq.weight"]
        assign(
            model.trf_blocks[l].attention.W_query.weight,
            q_raw
        )
        k_raw = weights[f"layers.{l}.attention.wk.weight"]
        assign(
            model.trf_blocks[l].attention.W_key.weight,
            k_raw
        )
        assign(
            model.trf_blocks[l].attention.W_value.weight,
            weights[f"layers.{l}.attention.wv.weight"]
        )
        assign(
            model.trf_blocks[l].attention.out_projection.weight,
            weights[f"layers.{l}.attention.wo.weight"]
        )
        assign(
            model.trf_blocks[l].norm1.scale,
            weights[f"layers.{l}.attention_norm.weight"]
        )

        # Load FeedForward weights
        assign(
            model.trf_blocks[l].ff.fc1.weight,
            weights[f"layers.{l}.feed_forward.w1.weight"]
        )
        # Meta names the gate/up/down projections w1/w3/w2; ours are fc1/fc2/fc3.
        assign(
            model.trf_blocks[l].ff.fc2.weight,
            weights[f"layers.{l}.feed_forward.w3.weight"]
        )
        assign(
            model.trf_blocks[l].ff.fc3.weight,
            weights[f"layers.{l}.feed_forward.w2.weight"]
        )
        assign(
            model.trf_blocks[l].norm2.scale,
            weights[f"layers.{l}.ffn_norm.weight"]
        )

    # Load output layer weights
    assign(model.final_norm.scale, weights["norm.weight"])
    assign(model.out_head.weight, weights["output.weight"])

    return
