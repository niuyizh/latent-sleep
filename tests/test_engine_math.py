import torch

from latent_sleep.engine import GenerationSettings, LatentEngine


def dummy_engine() -> LatentEngine:
    engine = LatentEngine.__new__(LatentEngine)
    engine.embedding = torch.nn.Embedding.from_pretrained(torch.eye(6, dtype=torch.float32))
    return engine


def test_no_noise_embedding_is_topk_weighted_sum() -> None:
    engine = dummy_engine()
    logits = torch.tensor([[0.0, 1.0, 3.0, 2.0, -1.0, -2.0]])
    settings = GenerationSettings(top_k=2, add_gumbel_noise=False)
    embedding, ids, weights, original_ids, original_weights = engine._latent_embedding(logits, settings)
    assert ids.tolist() == [[2, 3]]
    assert torch.equal(ids, original_ids)
    assert torch.allclose(weights, original_weights)
    expected = weights[0, 0] * torch.eye(6)[2] + weights[0, 1] * torch.eye(6)[3]
    assert torch.allclose(embedding[0], expected)


def test_sft_gumbel_keeps_original_topk_support() -> None:
    engine = dummy_engine()
    LatentEngine.seed_all(7)
    logits = torch.tensor([[0.0, 1.0, 3.0, 2.0, -1.0, -2.0]])
    settings = GenerationSettings(top_k=3, add_gumbel_noise=True, noise_mode="sft_topk")
    _, ids, weights, original_ids, _ = engine._latent_embedding(logits, settings)
    assert torch.equal(ids, original_ids)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1))

