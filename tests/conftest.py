import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

VOCAB = 256
LAYERS = 3
HEADS = 4
HIDDEN = 32
PREFIX = "Q: a\nA: b\n\n"


class ByteTokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": list(text.encode())}

    def decode(self, token_ids, skip_special_tokens=False):
        ids = [i for i in token_ids if not (skip_special_tokens and i == 0)]
        return bytes(ids).decode(errors="replace")


@pytest.fixture(params=[(Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM)])
def model(request):
    config_class, model_class = request.param
    torch.manual_seed(0)
    config = config_class(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=0,
        eos_token_id=0,
        attn_implementation="eager",
    )
    return model_class(config).eval()
