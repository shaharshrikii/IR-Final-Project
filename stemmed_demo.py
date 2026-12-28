import pickle
from collections import Counter, defaultdict
from math import log10, sqrt
from pathlib import Path

from shared_index import finish_index, write_shard
from stemming_tokenizer import tokenize

STEMMED_DEMO_ROOT = Path("indexes/demo_stemmed")


def stemmed_word_count(text, doc_id):
    counts = Counter(tokenize(text))
    return [(term, (doc_id, tf)) for term, tf in counts.items()]


def stemmed_binary_terms(text, target_id):
    return [(term, (target_id, 1)) for term in dict.fromkeys(tokenize(text))]


def build_demo():
    STEMMED_DEMO_ROOT.mkdir(parents=True, exist_ok=True)

    pages = [
        (101, "Mount Everest", "Everest climbing on Everest for 20,000 feet", []),
        (205, "Climbing Guide", "Well-known owner's equipment for climbers climbing", [(101, "Everest summit")]),
        (309, "Himalayas", "Mountains in Asia and climbed peaks", [(101, "Everest"), (205, "climbing")]),
    ]

    fields = {field: defaultdict(list) for field in ("body", "title", "anchor")}
    titles = {}
    for doc_id, title, body, links in pages:
        titles[doc_id] = title
        for term, posting in stemmed_word_count(body, doc_id):
            fields["body"][term].append(posting)
        for term, posting in stemmed_binary_terms(title, doc_id):
            fields["title"][term].append(posting)
        for target_id, text in links:
            for term, posting in stemmed_binary_terms(text, target_id):
                fields["anchor"][term].append(posting)

    for field, terms in fields.items():
        rows = ((term, sorted(set(postings))) for term, postings in terms.items())
        write_shard(STEMMED_DEMO_ROOT, field, 0, rows)
        finish_index(STEMMED_DEMO_ROOT, field, [0])

    # body_norms
    squared_norms = dict.fromkeys(titles, 0.0)
    for postings in fields["body"].values():
        idf = log10(len(titles) / len(postings))
        for doc_id, tf in postings:
            squared_norms[doc_id] += (tf * idf) ** 2
    norms = {doc_id: sqrt(value) for doc_id, value in squared_norms.items()}

    # fake scores to check equation
    pagerank = {101: 0.85, 205: 0.40, 309: 0.25}
    pageviews = {101: 50000, 205: 12000, 309: 8000}

    for name, values in [
        ("titles", titles),
        ("body_norms", norms),
        ("pagerank", pagerank),
        ("pageviews", pageviews),
    ]:
        with (STEMMED_DEMO_ROOT / f"{name}.pkl").open("wb") as file:
            pickle.dump(values, file)

    print(f"Done! Stemmed demo index saved to {STEMMED_DEMO_ROOT}")


if __name__ == "__main__":
    build_demo()