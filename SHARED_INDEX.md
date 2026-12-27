# Shared Wikipedia index

From the extracted project folder, run `python3 demo.py`. This uses three
synthetic articles and only the Python standard library. It builds all three
fields, moves the files, reopens them and checks the results in a temporary
directory. The Flask routes are still the starter templates.

## One tokenizer for the team

Import `tokenize` from `tokenizer.py` in both the builder and the server.
The rules come from the Assignment 3 GCP notebook. They lowercase the input,
match the original regular expression, skip the 198 NLTK English stopwords
and 21 extra corpus words, and preserve inflections. The English list is
bundled so Spark and Flask use the same vocabulary offline.

```python
from tokenizer import tokenize, word_count, binary_terms

assert tokenize("Coffee history Ethiopia trade") == ["coffee", "ethiopia", "trade"]
assert word_count("Everest Everest", 101) == [("everest", (101, 2))]
assert binary_terms("Everest Everest", 101) == [("everest", (101, 1))]
```

## Person 1 · Build and publish

Use a separate root for each build, for example `indexes/dev01`. Under it,
each of `body/`, `title/` and `anchor/` contains the staff `index.pkl` and
its numbered `.bin` files. The writer also creates per-shard statistics
and location files for the merge step. The server needs only the merged
index and binary files for each field.

| Field | Input | Posting for each distinct article |
| --- | --- | --- |
| body | Article text via `word_count` | (article ID, raw term frequency) |
| title | Article title via `binary_terms` | (article ID, 1) |
| anchor | Link label via `binary_terms` | (destination article ID, 1) |

For anchors, deduplicate identical (term, destination ID) pairs across
all source pages. Keep IDs that have a title in the corpus. Sort each term's
postings by ascending integer ID. Keep rare terms in this baseline. Assignment
3's separate document-frequency cutoff would discard valid title matches.

Use `token2bucket_id` for the same 124 shards as Assignment 3. With Spark,
distribute `tokenizer.py`, `shared_index.py` and `inverted_index_gcp.py` via
`sc.addPyFile`. Set the staff module's `PROJECT_ID` before distributing it.
The following function takes an RDD of (term, sorted list of postings)
with one row per term and writes one field to a fresh GCS prefix.

```python
from tokenizer import NUM_BUCKETS, token2bucket_id
from shared_index import write_shard, finish_index

def publish_field(postings, root, field, bucket_name):
    buckets = postings.partitionBy(NUM_BUCKETS, token2bucket_id)

    def write_partition(shard_id, rows):
        yield write_shard(root, field, shard_id, rows, bucket_name)

    shard_ids = buckets.mapPartitionsWithIndex(write_partition).collect()
    return finish_index(root, field, shard_ids, bucket_name)
```

Pass a bucket name such as `my-bucket` separately from the prefix
`indexes/dev01`. Publish the completed root to the team after all fields
and metadata are ready. Each posting uses the starter's six-byte format,
with four bytes for ID and two for frequency. The writer rejects frequencies
outside 1–65,535 to prevent silent truncation.

## Person 2 · Read and rank

Load the field once at startup. The team convention for TF-IDF is
`weight = raw_tf * log10(N / df)` for documents and queries, where N is
the number of indexed articles. Person 1 supplies `body_norms.pkl` with
each article's Euclidean norm over its full body vector. Skip zero norms.
For title and anchor ranking, count each distinct query term once per
matching article and return all matches. Use the top 100 for body search.

```python
from shared_index import FieldIndex
from tokenizer import tokenize

body = FieldIndex("indexes/dev01", "body")
for term in dict.fromkeys(tokenize("Everest climbing")):
    print(term, body.df[term], body.postings(term)[:3])
```

## Person 3 · Deploy and integrate

Copy all three shared Python modules with the Flask app. The starter
deployment command copies only the frontend. Put the field directories
and the following pickled dictionaries under the same local root.

| File | Owner | Keys and values |
| --- | --- | --- |
| `titles.pkl` | 1 | Integer article ID → original title string. N is the length of this dictionary. |
| `body_norms.pkl` | 1 | Integer article ID → float norm |
| `pagerank.pkl` | 3 | Integer article ID → float PageRank |
| `pageviews.pkl` | 3 | Integer article ID → integer views in August 2021 |

Keep integer IDs internally. Return string IDs in search results to match
`queries_train.json`. For PageRank and pageview requests, convert input IDs
to integers and preserve their order, including duplicates.

The only changes in the staff storage module are removal of an unused
pandas import and loading Google Cloud Storage inside `get_bucket` so the
local demo runs without cloud dependencies.
