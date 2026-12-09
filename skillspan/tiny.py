"""A tiny, randomly initialised BERT + WordPiece tokenizer built from the training
data. Used only for offline smoke tests of the pipeline (no model download)."""
from __future__ import annotations

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from .data import load_all


def tiny_encoder_and_tokenizer(spec: str = "tiny"):
    words = [" ".join(s.tokens) for s in load_all("train")]
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator(words, trainers.WordPieceTrainer(
        vocab_size=4000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]",
                                  cls_token="[CLS]", sep_token="[SEP]")
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=128, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=256, max_position_embeddings=256)
    return BertModel(cfg, add_pooling_layer=False), tok
