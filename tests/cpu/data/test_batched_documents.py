from types import SimpleNamespace

import pyarrow as pa
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.tokenization import _raw_chunk_is_valid, _raw_text_batch


@pytest.mark.cpu
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("eos", [None, "<eos>"])
def test_batch_matches_individual_documents(pack, append, eos):
    backend = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token=eos)
    cfg = SimpleNamespace(text_field="doc", append_eos=append, pack_sequences=pack, max_length=3)
    scalar = build_text_row_processor(tok, 3, "doc", append, not pack)
    for batch in (
        {"doc": [None, 17, "", "  ", "hello", "world hello world hello", "unknown"]},
        {"other": ["x", "y"]},
        {"doc": []},
    ):
        rows = [scalar({k: col[i] for k, col in batch.items()}) for i in range(len(next(iter(batch.values()))))]
        assert _raw_text_batch(batch, tokenizer=tok, config=cfg) == {
            k: [r[k] for r in rows] for k in ("input_ids", "attention_mask")
        }


@pytest.mark.cpu
def test_arrow_validity_respects_empty_null_zero_and_sliced_offsets():
    masks = pa.array([[0], [1, 1, 1], [1], [], [0], None], type=pa.list_(pa.int8()))
    assert _raw_chunk_is_valid(masks.slice(1, 2))
    assert _raw_chunk_is_valid(masks.slice(0, 0))
    for i in (0, 3, 4, 5):
        assert not _raw_chunk_is_valid(masks.slice(i, 1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
