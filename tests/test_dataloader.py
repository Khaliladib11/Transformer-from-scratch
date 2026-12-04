"""
Test suite for TranslationDataset padding
"""
import pytest
import torch

from src.dataloader import TranslationDataset
from src.transformer import Transformer


class FakeTokenizer:
    """Mimics tiktoken: token 0 is a real token ("!"), vocab is 0..n_vocab-1."""
    n_vocab = 10
    _ids = {"!": 0, "hi": 1, "bonjour": 2, "monde": 3}

    def encode(self, text):
        return [self._ids[w] for w in text.split()]


@pytest.fixture
def dataset():
    return TranslationDataset([("hi !", "bonjour monde !")], FakeTokenizer(), max_length=6)


def test_default_pad_id_is_outside_tokenizer_vocab(dataset):
    assert dataset.pad_token_id == FakeTokenizer.n_vocab
    assert dataset.vocab_size == FakeTokenizer.n_vocab + 1


def test_token_zero_is_kept_and_padding_uses_pad_id(dataset):
    src, trg = dataset[0]
    assert src.tolist() == [1, 0, 10, 10, 10, 10]
    assert trg.tolist() == [2, 3, 0, 10, 10, 10]


def test_token_zero_is_not_masked_by_the_model(dataset):
    src, _ = dataset[0]
    model = Transformer(embed_dim=32, src_vocab_size=dataset.vocab_size,
                        target_vocab_size=dataset.vocab_size, seq_len=6,
                        num_blocks=1, heads=2, pad_token_id=dataset.pad_token_id)
    mask = model.make_src_mask(src.unsqueeze(0))[0, 0, 0]
    assert mask.tolist() == [True, True, False, False, False, False]


def test_pad_id_inside_tokenizer_vocab_is_rejected():
    with pytest.raises(ValueError, match="real token"):
        TranslationDataset([], FakeTokenizer(), pad_token_id=0)


def test_custom_pad_id_outside_vocab_is_accepted():
    ds = TranslationDataset([("hi", "monde")], FakeTokenizer(), max_length=3, pad_token_id=12)
    assert ds.vocab_size == 13
    assert ds[0][0].tolist() == [1, 12, 12]


def test_real_tiktoken_exclamation_mark_survives_padding():
    tiktoken = pytest.importorskip("tiktoken")
    tokenizer = tiktoken.get_encoding("cl100k_base")
    assert tokenizer.encode("!") == [0]  # the reason pad_token_id=0 was a bug

    ds = TranslationDataset([("Hello!", "Bonjour le monde!")], tokenizer, max_length=8)
    src, trg = ds[0]
    assert ds.pad_token_id == tokenizer.n_vocab
    assert 0 in src.tolist() and 0 in trg.tolist()  # "!" kept as a real token
    assert (src != ds.pad_token_id).sum() == len(tokenizer.encode("Hello!"))
    assert torch.all(trg[len(tokenizer.encode("Bonjour le monde!")):] == ds.pad_token_id)
