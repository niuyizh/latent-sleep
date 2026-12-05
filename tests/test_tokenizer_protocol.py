from pathlib import Path

import pytest
from transformers import AutoTokenizer


@pytest.mark.parametrize("model_dir", ["models/latent-sft-top10", "models/latent-grpo-top10"])
def test_think_marker_protocol(model_dir: str) -> None:
    path = Path(model_dir)
    if not (path / "tokenizer.json").exists():
        pytest.skip("tokenizer has not been downloaded")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    think = tokenizer("<think>", add_special_tokens=False).input_ids
    end = tokenizer("</think>", add_special_tokens=False).input_ids
    assert think == [14023, 771, 29]
    assert end == [524, 27963, 29]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "1+1?"}], tokenize=True, add_generation_prompt=True
    )
    assert prompt[-len(think) :] == think

