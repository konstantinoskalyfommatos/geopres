"""The reduced model must encode with the same prompts as its backbone."""

import torch
from sentence_transformers import SentenceTransformer

from geopres import reduced_sentence_transformer as module


def test_reduced_model_keeps_backbone_prompts(monkeypatch):
    prompts = {"query": "Instruct: find the passage\nQuery:", "document": ""}
    backbone = SentenceTransformer(
        modules=[torch.nn.Identity()],
        prompts=prompts,
        default_prompt_name="query",
        device="cpu",
    )
    # Stands in for loading a real backbone, which would need the network.
    monkeypatch.setattr(module, "SentenceTransformer", lambda *a, **k: backbone)

    reduced = module.ReducedSentenceTransformer(
        "unused", torch.nn.Linear(4, 2), output_dim=2, device="cpu"
    )

    assert reduced.prompts == prompts
    assert reduced.default_prompt_name == "query"
