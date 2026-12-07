import base64
from unittest.mock import Mock

import pytest
import torch

from common.load_meta_llama_weights import load_weights_into_llama
from common.tokenization import text_to_token_ids, token_ids_to_text
from llama3.model import llama3_model
from llama3.model.llama3_model import Llama3Model
from llama3.model.llama3_tokenizer import Llama3Tokenizer
from llama3.save_load_model import load_llama3_modelweights as downloader


@pytest.fixture
def config():
    return {
        "vocab_size": 32,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 4,
        "n_kv_groups": 2,
        "n_layers": 2,
        "hidden_dim": 32,
        "rope_base": 500_000.0,
        "dtype": torch.float32,
    }


def _meta_checkpoint(model, n_layers):
    parameters = dict(model.named_parameters())
    mapping = {
        "tok_embeddings.weight": "tok_emb.weight",
        "norm.weight": "final_norm.scale",
        "output.weight": "out_head.weight",
    }
    for index in range(n_layers):
        for original, destination in (
            ("attention.wq", "attention.W_query.weight"),
            ("attention.wk", "attention.W_key.weight"),
            ("attention.wv", "attention.W_value.weight"),
            ("attention.wo", "attention.out_projection.weight"),
            ("attention_norm", "norm1.scale"),
            ("feed_forward.w1", "ff.fc1.weight"),
            ("feed_forward.w3", "ff.fc2.weight"),
            ("feed_forward.w2", "ff.fc3.weight"),
            ("ffn_norm", "norm2.scale"),
        ):
            mapping[f"layers.{index}.{original}.weight"] = (
                f"trf_blocks.{index}.{destination}"
            )
    assert set(mapping.values()) == set(parameters)
    weights = {
        original: torch.full(parameters[destination].shape, (index + 1) / 100)
        for index, (original, destination) in enumerate(mapping.items())
    }
    return mapping, weights


@pytest.mark.parametrize("instructionfinetuned", [False, True])
def test_download_fetches_only_original_meta_files(
    tmp_path, monkeypatch, capsys, instructionfinetuned
):
    cache_dir = tmp_path / "hub"
    snapshot = tmp_path / "snapshot"
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(downloader.constants, "HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setattr(downloader, "snapshot_download", download)

    tokenizer_path, checkpoint_path = downloader.download_llama3(
        instructionfinetuned=instructionfinetuned
    )

    suffix = "-Instruct" if instructionfinetuned else ""
    download.assert_called_once_with(
        repo_id=f"meta-llama/Meta-Llama-3-8B{suffix}",
        allow_patterns=[
            "original/consolidated.00.pth",
            "original/params.json",
            "original/tokenizer.model",
        ],
        cache_dir=cache_dir,
        token=True,
    )
    assert tokenizer_path == snapshot / "original" / "tokenizer.model"
    assert checkpoint_path == snapshot / "original" / "consolidated.00.pth"
    assert str(snapshot) in capsys.readouterr().out


def test_loader_copies_meta_checkpoint_into_grouped_query_model(tmp_path, config):
    model = Llama3Model(config)
    mapping, weights = _meta_checkpoint(model, config["n_layers"])
    head_dim = config["emb_dim"] // config["n_heads"]
    assert weights["layers.0.attention.wk.weight"].shape == (
        config["n_kv_groups"] * head_dim,
        config["emb_dim"],
    )
    checkpoint = tmp_path / "consolidated.00.pth"
    torch.save(weights, checkpoint)

    load_weights_into_llama(model, config, checkpoint)

    parameters = dict(model.named_parameters())
    for original, destination in mapping.items():
        torch.testing.assert_close(
            parameters[destination], weights[original], rtol=0, atol=0
        )
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, config["vocab_size"])
    assert torch.isfinite(logits).all()


def test_loader_rejects_multi_head_key_weights(tmp_path, config):
    model = Llama3Model(config)
    _, weights = _meta_checkpoint(model, config["n_layers"])
    weights["layers.0.attention.wk.weight"] = torch.ones(
        config["emb_dim"], config["emb_dim"]
    )
    checkpoint = tmp_path / "consolidated.00.pth"
    torch.save(weights, checkpoint)

    with pytest.raises(ValueError, match="Shape mismatch"):
        load_weights_into_llama(model, config, checkpoint)


@pytest.fixture
def tokenizer(tmp_path):
    # Stand-in for Meta's file: one rank per byte, so text encodes to its byte values.
    path = tmp_path / "tokenizer.model"
    path.write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    )
    return Llama3Tokenizer(path)


def test_tokenizer_special_ids_and_decode_hides_special_tokens(tokenizer):
    assert (tokenizer.bos_id, tokenizer.eos_id, tokenizer.eot_id) == (128000, 128001, 128009)
    assert tokenizer.vocab_size == 128_256

    ids = text_to_token_ids("hi", tokenizer)

    assert ids.tolist() == [[128000, 104, 105]]
    assert token_ids_to_text(ids, tokenizer) == "hi"
    assert tokenizer.decode([104, 105, tokenizer.eot_id, tokenizer.eos_id]) == "hi"


@pytest.mark.parametrize(
    ("instructionfinetuned", "expected_stop_id"), [(False, 128001), (True, 128009)]
)
def test_run_stops_on_eot_only_for_instruct_model(
    monkeypatch, config, tokenizer, instructionfinetuned, expected_stop_id
):
    load = Mock(return_value=(Llama3Model(config), tokenizer))
    output = torch.tensor([[128000, 104, 105]])
    sampled = Mock(return_value=output)
    monkeypatch.setattr(llama3_model, "get_llama3_model_using_weights", load)
    monkeypatch.setattr(llama3_model, "generate_text_from_inputsample", Mock(return_value=output))
    monkeypatch.setattr(
        llama3_model, "generate_text_from_inputsample_with_sampling", sampled
    )

    llama3_model.run_llama3_model(instructionfinetuned=instructionfinetuned)

    load.assert_called_once_with(instructionfinetuned=instructionfinetuned)
    assert sampled.call_args.kwargs["eos_id"] == expected_stop_id
