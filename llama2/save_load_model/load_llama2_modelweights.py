
from pathlib import Path
from huggingface_hub import constants, snapshot_download

# returns path to the tokenizer and checkpoint files
def download_llama2(instructionfinetuned: bool = False) -> tuple[Path, Path]:
    """Download files and return (tokenizer_path, checkpoint_path)."""
    # Honor HF_HOME/HF_HUB_CACHE so the checkpoint stays on the configured cache drive.
    cache_dir = Path(constants.HF_HUB_CACHE)
    print(f"Hugging Face model cache: {cache_dir}")

    model_name = "meta-llama/Llama-2-7b"
    if instructionfinetuned:
        model_name += "-chat"

    model_directory = snapshot_download(
        repo_id=model_name,
        allow_patterns=[ # allowed_patterns basically means which files to download from the repository
            "consolidated.00.pth",
            "params.json",
            "tokenizer.model",
        ],
        cache_dir=cache_dir,
        token=True,  # Use credentials saved by `hf auth login`; never hardcode a token.
    )
    
    print(f"Downloaded LLaMA 2 files: {model_directory}")
    
    snapshot_path = Path(model_directory)
    tokenizer_path = snapshot_path / "tokenizer.model"
    model_weights_checkpoint_path = snapshot_path / "consolidated.00.pth"
    
    return tokenizer_path, model_weights_checkpoint_path
