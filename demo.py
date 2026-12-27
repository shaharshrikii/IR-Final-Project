"""Build a tiny local index and verify the handoff between indexing and search."""

import pickle
from collections import defaultdict
from math import log10, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from shared_index import FieldIndex, finish_index, write_shard
from tokenizer import binary_terms, tokenize, word_count


def build_sample(root):
    # Each outgoing link is (destination article ID, displayed anchor text).
    pages = [
        (101, "Mount Everest", "Everest climbing on Everest", []),
        (205, "Climbing", "Climbing equipment", [(101, "Everest summit")]),
        (309, "Himalayas", "Mountains in Asia", [(101, "Everest"), (205, "climbing")]),
    ]
    fields = {field: defaultdict(list) for field in ("body", "title", "anchor")}
    titles = {}
    for doc_id, title, body, links in pages:
        titles[doc_id] = title
        for term, posting in word_count(body, doc_id):
            fields["body"][term].append(posting)
        for term, posting in binary_terms(title, doc_id):
            fields["title"][term].append(posting)
        for target_id, text in links:
            for term, posting in binary_terms(text, target_id):
                fields["anchor"][term].append(posting)

    for field, terms in fields.items():
        # Deduplicate repeated incoming links before writing binary postings.
        rows = ((term, sorted(set(postings))) for term, postings in terms.items())
        write_shard(root, field, 0, rows)
        finish_index(root, field, [0])

    squared_norms = dict.fromkeys(titles, 0.0)
    for postings in fields["body"].values():
        idf = log10(len(titles) / len(postings))
        for doc_id, tf in postings:
            squared_norms[doc_id] += (tf * idf) ** 2
    norms = {doc_id: sqrt(value) for doc_id, value in squared_norms.items()}
    for name, values in [("titles", titles), ("body_norms", norms)]:
        with (root / f"{name}.pkl").open("wb") as file:
            pickle.dump(values, file)


def check_sample(root):
    with (root / "titles.pkl").open("rb") as file:
        titles = pickle.load(file)
    with (root / "body_norms.pkl").open("rb") as file:
        norms = pickle.load(file)
    body = FieldIndex(root, "body")
    title = FieldIndex(root, "title")
    anchor = FieldIndex(root, "anchor")
    assert tokenize("The HISTORY of Everest climbing") == ["everest", "climbing"]
    assert body.postings("everest") == [(101, 2)]
    assert body.df["climbing"] == 2
    assert title.postings("everest") == [(101, 1)]
    assert anchor.postings("everest") == [(101, 1)]
    assert anchor.postings("climbing") == [(205, 1)]
    assert body.postings("unknown") == []
    assert titles[101] == "Mount Everest" and norms[101] > 0
    print("Body, title, incoming anchors and metadata passed.")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        source = Path(folder) / "build"
        build_sample(source)
        moved = source.rename(Path(folder) / "serve")
        check_sample(moved)
