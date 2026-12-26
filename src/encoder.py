"""Shared DistilBERT bi-encoder utilities for CourseMatch.

Used consistently across baselines, fine-tuning, evaluation, and the web app:
    - Masked mean pooling over token embeddings
    - L2 normalization (so inner product equals cosine similarity)
    - Length-sorted dynamic batching for fast CPU and GPU inference
"""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


BASE_MODEL_NAME = "distilbert-base-uncased"
QUERY_MAX_LEN = 64
COURSE_MAX_LEN = 256


def get_device() -> torch.device:
    """Select CUDA GPU if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mean_pooling(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Compute masked mean pooling over non-padding token embeddings."""
    mask_expanded = (
        attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    )
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
    return sum_embeddings / sum_mask


def load_encoder(
    model_name_or_path: str = BASE_MODEL_NAME,
    device: torch.device | None = None,
) -> tuple[AutoModel, AutoTokenizer, torch.device]:
    """Load tokenizer and encoder model in eval mode on the chosen device."""
    device = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModel.from_pretrained(model_name_or_path)
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def encode_texts(
    texts: list[str],
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int = COURSE_MAX_LEN,
    batch_size: int = 64,
    desc: str = "Encoding",
    show_progress: bool = True,
) -> np.ndarray:
    """Encode texts into L2-normalized dense embeddings of shape (N, hidden_dim).

    Sorts texts by character length before batching to minimize padding waste,
    then restores the original input order.
    """
    n = len(texts)
    if n == 0:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)

    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    batches: list[np.ndarray] = []
    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=desc, unit="batch")

    for start in iterator:
        batch_texts = sorted_texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**encoded)
        pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
        normalized = F.normalize(pooled, p=2, dim=1)
        batches.append(normalized.cpu().numpy().astype(np.float32))

    sorted_embeddings = np.vstack(batches)

    # Restore original order
    embeddings = np.empty_like(sorted_embeddings)
    for sorted_pos, orig_idx in enumerate(order):
        embeddings[orig_idx] = sorted_embeddings[sorted_pos]
    return embeddings
