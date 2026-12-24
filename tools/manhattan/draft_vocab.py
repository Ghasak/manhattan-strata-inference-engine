#!/usr/bin/env python3
"""Build an MTP draft vocabulary for strata-nemochonk (--mtp-draft-vocab PATH).

    PYTHONPATH=terminal:terminal/tools python3 tools/manhattan/draft_vocab.py \
        --tokenizer <model>/mistral-tokenizer --out draft-32k.ids --size 32768 <text files or globs ...>

Tokenizes the given text with the model's own tokenizer (terminal/tools/nemochonk_tokenizer.load_dir: vocab.json, merges.txt,
token_type.json, tokenizer.json), keeps every control token (ids 0..999 in Tekken) and then the most frequent ids until
--size, and writes them as little-endian int32. The draft head only proposes tokens; the full head still verifies every
token, so the list changes draft acceptance, never the output.
"""
from __future__ import annotations

import argparse
import collections
import glob
import struct
import sys

from nemochonk_tokenizer import load_dir

N_CONTROL = 1000   # Tekken: ids 0..999 are control / special tokens


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build an MTP draft vocabulary for strata-nemochonk (--mtp-draft-vocab PATH).")
    ap.add_argument("--tokenizer", required=True, help="folder with vocab.json, merges.txt, token_type.json, tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=32768)
    ap.add_argument("--max-chars", type=int, default=20000, help="characters read per file")
    ap.add_argument("--max-tokens", type=int, default=4_000_000)
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(argv)

    tok = load_dir(a.tokenizer)
    files = sorted({f for pat in a.inputs for f in (glob.glob(pat, recursive=True) or [pat])})
    count: collections.Counter[int] = collections.Counter()
    total = used = 0
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read(a.max_chars)
        except OSError:
            continue
        ids = tok.encode(text, parse_special=False)
        count.update(ids)
        total += len(ids)
        used += 1
        if total >= a.max_tokens:
            break
    if total == 0:
        print("no text read", file=sys.stderr)
        return 1

    keep = list(range(N_CONTROL))
    have = set(keep)
    for i, _ in count.most_common():
        if len(keep) >= a.size:
            break
        if i not in have:
            keep.append(i)
            have.add(i)
    covered = sum(k for i, k in count.items() if i in have)
    with open(a.out, "wb") as fh:
        fh.write(struct.pack(f"<{len(keep)}i", *keep))
    print(f"{used} files, {total} tokens, {len(count)} distinct ids -> {len(keep)} ids written to {a.out}; "
          f"they cover {100.0 * covered / total:.2f} % of the tokens")
    assert len(keep) == len(set(keep)) and all(0 <= i for i in keep)   # what the engine checks at load
    return 0


if __name__ == "__main__":
    sys.exit(main())
