"""Tweet cleaning, data loading and sentence-embedding helpers."""

import os
import re
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd

from modeling.config import ENCODER_NAME, HF_TOKEN, SPLITS

_URL = re.compile(r"http\S+|www\S+|https\S+")
_USER = re.compile(r"@\S+")
_RT = re.compile(r"^RT\s+")


def clean_tweet(text) -> str:
    """Delete URLs, mask user mentions as [USER], strip a leading retweet marker."""
    text = _URL.sub("", str(text))
    text = _USER.sub("[USER]", text)
    text = _RT.sub("", text)
    return text.strip()


def load_split(name: str) -> pd.DataFrame:
    """Load one official split and add a `cleaned_text` column."""
    path = SPLITS[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the data first: `make data`.")
    df = pd.read_csv(path, sep="\t")
    df["cleaned_text"] = df["tweet_text"].apply(clean_tweet)
    return df


def get_device() -> str:
    """Prefer Apple-silicon GPU (mps), then CUDA, then CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=2)
def load_encoder(name: str = ENCODER_NAME, device: str | None = None):
    """Load (once per process) the frozen sentence encoder."""
    # The twitter-roberta repo only ships pytorch_model.bin, so transformers starts a background
    # thread that fetches a safetensors conversion from the Hub. That download can hang and the
    # interpreter then never exits; the .bin weights work fine, so switch the conversion off.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device or get_device(), token=HF_TOKEN)


def embed(
    texts: Iterable[str],
    encoder=None,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """Encode texts into L2-normalised sentence embeddings (row-wise, stateless: no leakage)."""
    encoder = encoder or load_encoder()
    return encoder.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )
