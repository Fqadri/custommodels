import os
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# Llama 2 used Google's SentencePiece tokenizer instead of OpenAI's BPE tokenizer based on the Tiktoken library
# Llama 3, however, reverted back to using the BPE tokenizer from Tiktoken; specifically, it uses the GPT-4 tokenizer with an extended vocabulary
class Llama3Tokenizer:
    """Thin wrapper around tiktoken that keeps track of Llama-3 special IDs."""
    def __init__(self, model_path: str | Path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)

        # tiktoken only accepts string paths.
        mergeable = load_tiktoken_bpe(str(model_path))

        # hard-coded from Meta's tokenizer.json
        self.special = {
            "<|begin_of_text|>": 128000,
            "<|end_of_text|>": 128001,
            "<|start_header_id|>": 128006,
            "<|end_header_id|>": 128007,
            "<|eot_id|>": 128009,
        }
        self.special.update({f"<|reserved_{i}|>": 128002 + i
                             for i in range(254)  # IDs 128002 through 128255
                             if 128002 + i not in self.special.values()})

        self.model = tiktoken.Encoding(
            name=Path(model_path).name,
            pat_str=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
                    r"|\p{N}{1,3}"
                    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
                    r"|\s*[\r\n]+"
                    r"|\s+(?!\S)"
                    r"|\s+",
            mergeable_ranks=mergeable,
            special_tokens=self.special,
        )

    # LLaMA prompts start with BOS; EOS is left for the model to generate.
    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        ids = ([self.bos_id] if bos else []) + self.model.encode(text)
        if eos:
            ids.append(self.eos_id)
        return ids

    # tiktoken prints special tokens as text (e.g. "<|begin_of_text|>"); drop them like SentencePiece does for LLaMA 2.
    def decode(self, ids: list[int]) -> str:
        special_ids = set(self.special.values())
        return self.model.decode([i for i in ids if i not in special_ids])

    @property
    def bos_id(self) -> int:
        return self.special["<|begin_of_text|>"]

    # The base model ends a document with <|end_of_text|>.
    @property
    def eos_id(self) -> int:
        return self.special["<|end_of_text|>"]

    # The instruct model ends each chat turn with <|eot_id|> and rarely emits <|end_of_text|>.
    @property
    def eot_id(self) -> int:
        return self.special["<|eot_id|>"]

    @property
    def vocab_size(self) -> int:
        return self.model.n_vocab