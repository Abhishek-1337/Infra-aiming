"""LoRA merge (module 19): tinyserve's merged weights must match PEFT's merge_and_unload."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tinyserve.loader import load_model
from tinyserve.lora import load_adapter, merge_into_state_dict

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def adapter_dir(tmp_path_factory, loaded):
    """A small random LoRA adapter (B != 0, so it actually changes the model)."""
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    _, _, path, _ = loaded
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False)
    torch.manual_seed(0)
    pm = peft.get_peft_model(hf, cfg)
    for n, p in pm.named_parameters():  # make the update big enough to change greedy output
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    out = tmp_path_factory.mktemp("adapter")
    pm.save_pretrained(out)
    merged = pm.merge_and_unload().eval()
    return out, merged


def _logits(model, ids):
    with torch.no_grad():
        logits, _ = model.forward_simple(torch.tensor([ids]))
    return logits[0, -1]


def test_merged_logits_match_peft(loaded, adapter_dir):
    base_model, _, path, tok = loaded
    out, peft_merged = adapter_dir
    ids = tok(PROMPT)["input_ids"]
    ours, _, _ = load_model(str(path), device="cpu", dtype="float32", lora=str(out))
    with torch.no_grad():
        ref = peft_merged(torch.tensor([ids])).logits[0, -1]
    got = _logits(ours, ids)
    assert torch.allclose(got, ref, atol=1e-4), (got - ref).abs().max()
    # and the adapter really changed something
    assert (got - _logits(base_model, ids)).abs().max() > 1e-2


def test_merge_math_by_hand(tmp_path):
    """W' = W + (alpha/r) * B @ A, computed in fp32."""
    W = torch.randn(6, 5)
    A, B = torch.randn(2, 5), torch.randn(6, 2)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}))
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    state = {"model.layers.0.self_attn.q_proj.weight": W.clone()}
    merged = merge_into_state_dict(state, load_adapter(str(tmp_path)))
    assert merged == ["model.layers.0.self_attn.q_proj.weight"]
    assert torch.allclose(state[merged[0]], W + 2.0 * B @ A, atol=1e-6)


def test_wrong_base_model_is_rejected(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}))
    save_file(
        {
            "base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight": torch.zeros(2, 5),
            "base_model.model.model.layers.99.self_attn.q_proj.lora_B.weight": torch.zeros(6, 2),
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    with pytest.raises(KeyError):
        merge_into_state_dict({}, load_adapter(str(tmp_path)))
