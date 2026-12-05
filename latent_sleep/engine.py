from __future__ import annotations

import copy
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import extract_answer, has_boxed_answer, is_correct


NoiseMode = Literal["sft_topk", "grpo_nucleus"]


@dataclass(frozen=True)
class GenerationSettings:
    max_latent_steps: int = 128
    max_explicit_tokens: int = 128
    top_k: int = 10
    temperature: float = 0.6
    top_p: float = 0.95
    add_gumbel_noise: bool = False
    gumbel_temperature: float = 1.0
    noise_scale: float = 1.0
    use_one_sided_gumbel: bool = False
    noise_mode: NoiseMode = "sft_topk"


@dataclass
class PrefixState:
    cache: Any
    attention_length: int
    forward_steps: int
    logits: torch.Tensor


@dataclass
class Trace:
    seed: int
    settings: GenerationSettings
    latent_embeddings: list[torch.Tensor] = field(default_factory=list)
    hidden_last: list[torch.Tensor] = field(default_factory=list)
    topk_ids: list[torch.Tensor] = field(default_factory=list)
    topk_weights: list[torch.Tensor] = field(default_factory=list)
    topk_original_ids: list[torch.Tensor] = field(default_factory=list)
    topk_original_weights: list[torch.Tensor] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    entropies_temperature_0_6: list[float] = field(default_factory=list)
    hidden_norms: list[float] = field(default_factory=list)
    embedding_norms: list[float] = field(default_factory=list)
    hidden_cosines: list[float | None] = field(default_factory=list)
    embedding_deltas: list[float | None] = field(default_factory=list)
    topk_effective_support: list[float] = field(default_factory=list)
    distance_to_top1_embedding: list[float] = field(default_factory=list)
    latent_top1_ids: list[int] = field(default_factory=list)
    rng_after_embedding: list[dict[str, Any]] = field(default_factory=list)
    intermediate_hidden: list[torch.Tensor] = field(default_factory=list)
    explicit_ids: list[int] = field(default_factory=list)
    explicit_text: str = ""
    predicted_answer: str = ""
    correct: bool | None = None
    stopped_on_end: bool = False
    truncated_latent: bool = False
    truncated_explicit: bool = False
    format_error: bool = False
    elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    forward_steps: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "settings": asdict(self.settings),
            "final_text": self.explicit_text,
            "predicted_answer": self.predicted_answer,
            "correct": self.correct,
            "latent_steps": len(self.latent_embeddings),
            "explicit_tokens": len(self.explicit_ids),
            "total_steps": len(self.latent_embeddings) + len(self.explicit_ids),
            "forward_steps": self.forward_steps,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_memory_bytes": self.peak_memory_bytes,
            "stopped_on_end": self.stopped_on_end,
            "truncated_latent": self.truncated_latent,
            "truncated_explicit": self.truncated_explicit,
            "format_error": self.format_error,
            "entropy": self.entropies,
            "entropy_temperature_0_6": self.entropies_temperature_0_6,
            "hidden_norm": self.hidden_norms,
            "embedding_norm": self.embedding_norms,
            "hidden_cosine": self.hidden_cosines,
            "embedding_delta": self.embedding_deltas,
            "topk_effective_support": self.topk_effective_support,
            "distance_to_top1_embedding": self.distance_to_top1_embedding,
            "latent_top1_ids": self.latent_top1_ids,
        }

    def tensors(self) -> dict[str, Any]:
        def stack(values: list[torch.Tensor], shape: tuple[int, ...]) -> torch.Tensor:
            return torch.stack(values) if values else torch.empty(shape)

        hidden_size = self.hidden_last[0].numel() if self.hidden_last else 0
        top_k = self.settings.top_k
        return {
            # BF16 preserves the exact values that entered the BF16 model. Converting
            # these states to FP16 can perturb endpoint replay despite similar size.
            "latent_embeddings": stack(self.latent_embeddings, (0, hidden_size)).bfloat16(),
            "hidden_last": stack(self.hidden_last, (0, hidden_size)).bfloat16(),
            "topk_ids": stack(self.topk_ids, (0, top_k)).long(),
            "topk_weights": stack(self.topk_weights, (0, top_k)).half(),
            "topk_original_ids": stack(self.topk_original_ids, (0, top_k)).long(),
            "topk_original_weights": stack(self.topk_original_weights, (0, top_k)).half(),
            "intermediate_hidden": (
                torch.stack(self.intermediate_hidden).bfloat16()
                if self.intermediate_hidden
                else torch.empty((0,))
            ),
            "rng_after_embedding": self.rng_after_embedding,
            "explicit_ids": torch.tensor(self.explicit_ids, dtype=torch.long),
        }


class LatentEngine:
    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        revision: str | None = None,
    ) -> None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.device = torch.device(device)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.dtype = dtype_map[dtype]
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, revision=revision, local_files_only=Path(self.model_path).exists()
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            revision=revision,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
            local_files_only=Path(self.model_path).exists(),
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.embedding = self.model.get_input_embeddings()
        self.think_ids = [int(x) for x in self.tokenizer("<think>", add_special_tokens=False)["input_ids"]]
        self.end_think_ids = [int(x) for x in self.tokenizer("</think>", add_special_tokens=False)["input_ids"]]
        if not self.think_ids or not self.end_think_ids:
            raise ValueError(f"Empty think markers: {self.think_ids=} {self.end_think_ids=}")
        # The official code uses the first </think> token as the latent stop trigger,
        # then feeds the complete multi-token marker before explicit decoding.
        self.end_think_id = self.end_think_ids[0]
        # Preserve every model-declared stop id.  The SFT release declares three
        # EOS ids in generation_config.json whereas tokenizer.eos_token_id only
        # exposes one of them.
        declared_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if declared_eos is None:
            declared_eos = []
        elif isinstance(declared_eos, int):
            declared_eos = [declared_eos]
        self.eos_ids = {int(x) for x in declared_eos}
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0:
            self.eos_ids.add(eot)

    def build_prompt(self, problem: str) -> torch.Tensor:
        messages = [
            {
                "role": "user",
                "content": "Please reason step by step, and put your final answer within \\boxed{}.\n"
                + problem,
            }
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids[-len(self.think_ids) :] != self.think_ids:
            ids.extend(self.think_ids)
        return torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)

    @staticmethod
    def seed_all(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def capture_rng(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().cpu(),
        }
        if self.device.type == "cuda":
            state["torch_cuda"] = torch.cuda.get_rng_state(self.device).cpu()
        return state

    def restore_rng(self, state: dict[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        if self.device.type == "cuda" and "torch_cuda" in state:
            torch.cuda.set_rng_state(state["torch_cuda"], self.device)

    def _forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        cache: Any = None,
        attention_length: int,
        capture_layers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor | None]:
        attention_mask = torch.ones(
            (1, attention_length), dtype=torch.long, device=self.device
        )
        outputs = self.model.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=capture_layers,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state[:, -1, :]
        logits = self.model.lm_head(hidden).float()
        layers = None
        if capture_layers and outputs.hidden_states is not None:
            layers = torch.stack([layer[:, -1, :].squeeze(0) for layer in outputs.hidden_states])
        return hidden, logits, outputs.past_key_values, layers

    @staticmethod
    def _entropy(logits: torch.Tensor) -> float:
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        return float((-(probs * log_probs).sum(dim=-1)).item())

    def _latent_embedding(
        self, logits: torch.Tensor, settings: GenerationSettings
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        top_logits, original_ids = torch.topk(logits, settings.top_k, dim=-1)
        original_weights = torch.softmax(top_logits, dim=-1)
        if not settings.add_gumbel_noise:
            chosen_ids = original_ids
            chosen_weights = original_weights
        elif settings.noise_mode == "sft_topk":
            log_probs = torch.log_softmax(top_logits, dim=-1)
            gumbels = -torch.empty_like(log_probs).exponential_().log()
            scores = log_probs + settings.noise_scale * gumbels
            chosen_ids = original_ids
            chosen_weights = torch.softmax(scores / settings.gumbel_temperature, dim=-1)
        elif settings.noise_mode == "grpo_nucleus":
            full_log_probs = torch.log_softmax(logits, dim=-1)
            full_probs = full_log_probs.exp()
            sorted_probs, sorted_ids = torch.sort(full_probs, descending=True, dim=-1)
            cumulative = sorted_probs.cumsum(dim=-1)
            valid_sorted = (cumulative - sorted_probs) < settings.top_p
            valid_sorted[:, : settings.top_k] = True
            valid = torch.zeros_like(valid_sorted).scatter(1, sorted_ids, valid_sorted)
            sampling_log_probs = full_log_probs.masked_fill(~valid, float("-inf"))
            gumbels = -torch.empty_like(sampling_log_probs).exponential_().log()
            gumbels = gumbels.clamp(-1.5, 3.0)
            if settings.use_one_sided_gumbel:
                gumbels = gumbels + 1.5
            scores = sampling_log_probs + settings.noise_scale * gumbels
            chosen_scores, chosen_ids = torch.topk(scores, settings.top_k, dim=-1)
            chosen_weights = torch.softmax(
                chosen_scores / settings.gumbel_temperature, dim=-1
            )
        else:
            raise ValueError(f"Unknown noise mode: {settings.noise_mode}")
        token_embeddings = F.embedding(chosen_ids, self.embedding.weight)
        embedding = (token_embeddings * chosen_weights.to(token_embeddings.dtype).unsqueeze(-1)).sum(dim=1)
        return (
            embedding,
            chosen_ids,
            chosen_weights,
            original_ids,
            original_weights,
        )

    @staticmethod
    def _sample_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
        if temperature <= 0:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits / temperature, dim=-1)
        sorted_probs, sorted_ids = torch.sort(probs, descending=True, dim=-1)
        cumulative = sorted_probs.cumsum(dim=-1)
        remove = cumulative - sorted_probs >= top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_ids.gather(-1, sampled).item())

    def _record_transition(
        self,
        trace: Trace,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        embedding: torch.Tensor,
        chosen_ids: torch.Tensor,
        chosen_weights: torch.Tensor,
        original_ids: torch.Tensor,
        original_weights: torch.Tensor,
        layers: torch.Tensor | None,
    ) -> None:
        hidden_cpu = hidden.squeeze(0).detach().float().cpu()
        embedding_cpu = embedding.squeeze(0).detach().float().cpu()
        previous_hidden = trace.hidden_last[-1] if trace.hidden_last else None
        previous_embedding = trace.latent_embeddings[-1] if trace.latent_embeddings else None
        trace.hidden_cosines.append(
            None
            if previous_hidden is None
            else float(F.cosine_similarity(previous_hidden, hidden_cpu, dim=0).item())
        )
        trace.embedding_deltas.append(
            None
            if previous_embedding is None
            else float(torch.linalg.vector_norm(embedding_cpu - previous_embedding).item())
        )
        trace.hidden_last.append(hidden_cpu)
        trace.latent_embeddings.append(embedding_cpu)
        trace.topk_ids.append(chosen_ids.squeeze(0).detach().cpu())
        trace.topk_weights.append(chosen_weights.squeeze(0).detach().float().cpu())
        trace.topk_original_ids.append(original_ids.squeeze(0).detach().cpu())
        trace.topk_original_weights.append(original_weights.squeeze(0).detach().float().cpu())
        trace.entropies.append(self._entropy(logits))
        trace.entropies_temperature_0_6.append(self._entropy(logits / 0.6))
        trace.hidden_norms.append(float(torch.linalg.vector_norm(hidden_cpu).item()))
        trace.embedding_norms.append(float(torch.linalg.vector_norm(embedding_cpu).item()))
        weights_f32 = chosen_weights.squeeze(0).detach().float()
        mixture_entropy = -(weights_f32 * weights_f32.clamp_min(1e-12).log()).sum()
        trace.topk_effective_support.append(float(mixture_entropy.exp().item()))
        top1_embedding = self.embedding.weight[chosen_ids[0, 0]].detach().float().cpu()
        trace.distance_to_top1_embedding.append(
            float(torch.linalg.vector_norm(embedding_cpu - top1_embedding).item())
        )
        trace.latent_top1_ids.append(int(logits.argmax(dim=-1).item()))
        trace.rng_after_embedding.append(self.capture_rng())
        if layers is not None:
            trace.intermediate_hidden.append(layers.detach().float().cpu())

    def _finish_explicit(
        self,
        trace: Trace,
        cache: Any,
        attention_length: int,
        logits_after_prefix: torch.Tensor,
        settings: GenerationSettings,
    ) -> None:
        end_ids = torch.tensor([self.end_think_ids], device=self.device)
        _, logits, cache, _ = self._forward(
            input_ids=end_ids,
            cache=cache,
            attention_length=attention_length + len(self.end_think_ids),
        )
        trace.forward_steps += 1
        attention_length += len(self.end_think_ids)
        for explicit_step in range(settings.max_explicit_tokens):
            token_id = self._sample_token(logits, settings.temperature, settings.top_p)
            trace.explicit_ids.append(token_id)
            if token_id in self.eos_ids:
                break
            token = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
            _, logits, cache, _ = self._forward(
                input_ids=token,
                cache=cache,
                attention_length=attention_length + 1,
            )
            trace.forward_steps += 1
            attention_length += 1
        else:
            trace.truncated_explicit = True
        trace.explicit_text = self.tokenizer.decode(
            trace.explicit_ids, skip_special_tokens=False
        )

    def generate(
        self,
        problem: str,
        seed: int,
        settings: GenerationSettings,
        gold: str | None = None,
        capture_layers: bool = False,
    ) -> Trace:
        self.seed_all(seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        trace = Trace(seed=seed, settings=settings)
        prompt_ids = self.build_prompt(problem)
        with torch.inference_mode():
            hidden, logits, cache, layers = self._forward(
                input_ids=prompt_ids,
                attention_length=prompt_ids.shape[1],
                capture_layers=capture_layers,
            )
            trace.forward_steps = 1
            attention_length = int(prompt_ids.shape[1])
            for _ in range(settings.max_latent_steps):
                if int(logits.argmax(dim=-1).item()) == self.end_think_id:
                    trace.stopped_on_end = True
                    break
                embedding, ids, weights, original_ids, original_weights = self._latent_embedding(
                    logits, settings
                )
                self._record_transition(
                    trace,
                    hidden,
                    logits,
                    embedding,
                    ids,
                    weights,
                    original_ids,
                    original_weights,
                    layers,
                )
                hidden, logits, cache, layers = self._forward(
                    inputs_embeds=embedding.unsqueeze(1),
                    cache=cache,
                    attention_length=attention_length + 1,
                    capture_layers=capture_layers,
                )
                trace.forward_steps += 1
                attention_length += 1
            else:
                trace.truncated_latent = True
            self._finish_explicit(trace, cache, attention_length, logits, settings)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            trace.peak_memory_bytes = int(torch.cuda.max_memory_allocated(self.device))
        trace.elapsed_seconds = time.perf_counter() - started
        trace.predicted_answer = extract_answer(trace.explicit_text)
        # Correctness follows the official evaluator's last-number fallback, but
        # format compliance is tracked independently as a closed \boxed{...}.
        trace.format_error = not has_boxed_answer(trace.explicit_text)
        if gold is not None:
            trace.correct = is_correct(trace.predicted_answer, gold)
        return trace

    def replay_prefix(
        self,
        problem: str,
        latent_embeddings: list[torch.Tensor] | torch.Tensor,
        stop_before: int,
    ) -> PrefixState:
        prompt_ids = self.build_prompt(problem)
        with torch.inference_mode():
            _, logits, cache, _ = self._forward(
                input_ids=prompt_ids, attention_length=prompt_ids.shape[1]
            )
            attention_length = int(prompt_ids.shape[1])
            forward_steps = 1
            for index in range(stop_before):
                embedding = latent_embeddings[index].to(self.device, dtype=self.dtype).view(1, 1, -1)
                _, logits, cache, _ = self._forward(
                    inputs_embeds=embedding,
                    cache=cache,
                    attention_length=attention_length + 1,
                )
                attention_length += 1
                forward_steps += 1
        return PrefixState(
            cache=cache,
            attention_length=attention_length,
            forward_steps=forward_steps,
            logits=logits.detach(),
        )

    @staticmethod
    def cache_to_cpu(cache: Any) -> tuple[tuple[torch.Tensor, ...], ...]:
        legacy = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
        return tuple(
            tuple(tensor.detach().to(device="cpu", dtype=torch.bfloat16) for tensor in layer)
            for layer in legacy
        )

    def continue_from_embedding(
        self,
        prefix: PrefixState,
        embedding: torch.Tensor,
        seed: int,
        settings: GenerationSettings,
        gold: str | None = None,
        rng_state: dict[str, Any] | None = None,
    ) -> Trace:
        if rng_state is None:
            self.seed_all(seed)
        else:
            self.restore_rng(rng_state)
        trace = Trace(seed=seed, settings=settings)
        trace.latent_embeddings.append(embedding.detach().float().cpu().view(-1))
        trace.embedding_norms.append(float(torch.linalg.vector_norm(embedding.float()).item()))
        trace.embedding_deltas.append(None)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        cache = copy.deepcopy(prefix.cache)
        attention_length = prefix.attention_length
        with torch.inference_mode():
            hidden, logits, cache, layers = self._forward(
                inputs_embeds=embedding.to(self.device, dtype=self.dtype).view(1, 1, -1),
                cache=cache,
                attention_length=attention_length + 1,
            )
            attention_length += 1
            trace.forward_steps = 1
            for _ in range(max(0, settings.max_latent_steps - 1)):
                if int(logits.argmax(dim=-1).item()) == self.end_think_id:
                    trace.stopped_on_end = True
                    break
                next_embedding, ids, weights, original_ids, original_weights = self._latent_embedding(
                    logits, settings
                )
                self._record_transition(
                    trace,
                    hidden,
                    logits,
                    next_embedding,
                    ids,
                    weights,
                    original_ids,
                    original_weights,
                    layers,
                )
                hidden, logits, cache, layers = self._forward(
                    inputs_embeds=next_embedding.unsqueeze(1),
                    cache=cache,
                    attention_length=attention_length + 1,
                )
                attention_length += 1
                trace.forward_steps += 1
            else:
                trace.truncated_latent = True
            self._finish_explicit(trace, cache, attention_length, logits, settings)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            trace.peak_memory_bytes = int(torch.cuda.max_memory_allocated(self.device))
        trace.elapsed_seconds = time.perf_counter() - started
        trace.predicted_answer = extract_answer(trace.explicit_text)
        trace.format_error = not has_boxed_answer(trace.explicit_text)
        if gold is not None:
            trace.correct = is_correct(trace.predicted_answer, gold)
        return trace

    def force_end_from_prefix(
        self,
        prefix: PrefixState,
        seed: int,
        settings: GenerationSettings,
        gold: str | None = None,
    ) -> Trace:
        """Insert the complete end marker at an existing prefix and decode an answer."""
        self.seed_all(seed)
        trace = Trace(seed=seed, settings=settings)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        cache = copy.deepcopy(prefix.cache)
        with torch.inference_mode():
            self._finish_explicit(
                trace,
                cache,
                prefix.attention_length,
                prefix.logits,
                settings,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            trace.peak_memory_bytes = int(torch.cuda.max_memory_allocated(self.device))
        trace.elapsed_seconds = time.perf_counter() - started
        trace.predicted_answer = extract_answer(trace.explicit_text)
        trace.format_error = not has_boxed_answer(trace.explicit_text)
        if gold is not None:
            trace.correct = is_correct(trace.predicted_answer, gold)
        return trace

    def close(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

