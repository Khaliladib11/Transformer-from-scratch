from torch.utils.data import Dataset
import torch


class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length=100, pad_token_id=None):
        """
        pairs: list of (english_text, french_text) tuples
        tokenizer: a tiktoken tokenizer object (anything with `encode()` and `n_vocab`)
        max_length: max sequence length
        pad_token_id: ID used for padding. Defaults to `tokenizer.n_vocab`, an ID the
            tokenizer never produces. Don't use 0: in tiktoken, token 0 is "!", so real
            "!" tokens would be masked out as padding.

        The padding ID must not collide with a real token. Build the model with
        `vocab_size` (which includes the padding ID) and the same `pad_token_id`:

            dataset = TranslationDataset(pairs, tokenizer)
            model = Transformer(..., src_vocab_size=dataset.vocab_size,
                                target_vocab_size=dataset.vocab_size,
                                pad_token_id=dataset.pad_token_id)
        """
        if pad_token_id is None:
            pad_token_id = tokenizer.n_vocab
        elif pad_token_id < tokenizer.n_vocab:
            raise ValueError(
                f"pad_token_id={pad_token_id} is a real token in this tokenizer "
                f"(n_vocab={tokenizer.n_vocab}); real tokens with that ID would be "
                f"masked as padding. Use an ID >= {tokenizer.n_vocab}."
            )

        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        # embedding size needed so the padding ID is a valid index
        self.vocab_size = pad_token_id + 1

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, trg_text = self.pairs[idx]

        # Tokenize
        src_tokens = self.tokenizer.encode(src_text)[:self.max_length]
        trg_tokens = self.tokenizer.encode(trg_text)[:self.max_length]

        # Pad
        src_padded = src_tokens + [self.pad_token_id] * (self.max_length - len(src_tokens))
        trg_padded = trg_tokens + [self.pad_token_id] * (self.max_length - len(trg_tokens))

        # Convert to tensors
        src_tensor = torch.tensor(src_padded, dtype=torch.long)
        trg_tensor = torch.tensor(trg_padded, dtype=torch.long)

        return src_tensor, trg_tensor
