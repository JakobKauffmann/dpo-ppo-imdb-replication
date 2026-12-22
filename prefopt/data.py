"""IMDb prompts, SFT blocks, and the ground-truth sentiment reward."""

import random

import torch

from .modeling import autocast


def load_reviews(split, seed=0):
    from datasets import load_dataset
    texts = load_dataset("stanfordnlp/imdb", split=split)["text"]
    texts = [t.replace("<br />", " ") for t in texts]
    random.Random(seed).shuffle(texts)  # the raw split is sorted by label
    return texts


def sft_blocks(token_lists, block, limit=None):
    """Cut each review into consecutive blocks from its start. Short tails are dropped."""
    out = [t[i:i + block] for t in token_lists for i in range(0, len(t) - block + 1, block)]
    random.Random(0).shuffle(out)
    return torch.tensor(out[:limit])


def make_prompts(token_lists, pad_id, n, seed=0, lo=2, hi=8):
    """Review prefixes of 2 to 8 tokens (appendix C.1), left-padded to length hi."""
    rng = random.Random(seed)
    ids = torch.full((n, hi), pad_id)
    mask = torch.zeros((n, hi), dtype=torch.long)
    usable = [t for t in token_lists if len(t) >= hi]
    if len(usable) < n:
        raise ValueError(f"asked for {n} prompts, only {len(usable)} reviews are long enough")
    for row, toks in enumerate(usable[:n]):
        k = rng.randint(lo, hi)
        ids[row, hi - k:] = torch.tensor(toks[:k])
        mask[row, hi - k:] = 1
    return ids, mask


class SentimentReward:
    """Ground-truth reward: p(positive | prompt + completion) from a public classifier."""

    def __init__(self, name, tokenizer, device, batch=128):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.clf = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        labels = {v.upper(): k for k, v in self.clf.config.id2label.items()}
        self.pos = labels["POSITIVE"]
        self.policy_tok, self.device, self.batch = tokenizer, device, batch

    def texts(self, prompt, mask, comp):
        rows = [torch.cat([p[m.bool()], c]).tolist() for p, m, c in zip(prompt, mask, comp)]
        return self.policy_tok.batch_decode(rows, skip_special_tokens=True)

    @torch.no_grad()
    def __call__(self, prompt, mask, comp):
        out, texts = [], self.texts(prompt, mask, comp)
        for i in range(0, len(texts), self.batch):
            enc = self.tok(texts[i:i + self.batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to(self.device)
            with autocast(self.device):
                logits = self.clf(**enc).logits
            out.append(logits.float().softmax(-1)[:, self.pos])
        return torch.cat(out)
