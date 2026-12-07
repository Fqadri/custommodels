from pathlib import Path

from huggingface_hub import constants, snapshot_download


# returns path to the tokenizer and checkpoint files
def download_llama3(instructionfinetuned: bool = False) -> tuple[Path, Path]:
    """Download files and return (tokenizer_path, checkpoint_path)."""
    # Honor HF_HOME/HF_HUB_CACHE so the checkpoint stays on the configured cache drive.
    cache_dir = Path(constants.HF_HUB_CACHE)
    print(f"Hugging Face model cache: {cache_dir}")

    model_name = "meta-llama/Meta-Llama-3-8B"
    if instructionfinetuned:
        model_name += "-Instruct"

    model_directory = snapshot_download(
        repo_id=model_name,
        # Meta's original format lives under original/; the repo root holds Hugging Face safetensors.
        allow_patterns=[
            "original/consolidated.00.pth",
            "original/params.json",
            "original/tokenizer.model",
        ],
        cache_dir=cache_dir,
        token=True,  # Use credentials saved by `hf auth login`; never hardcode a token.
    )

    print(f"Downloaded LLaMA 3 files: {model_directory}")

    original_path = Path(model_directory) / "original"
    tokenizer_path = original_path / "tokenizer.model"
    model_weights_checkpoint_path = original_path / "consolidated.00.pth"

    return tokenizer_path, model_weights_checkpoint_path
