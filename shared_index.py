"""Shared Wikipedia index format. One field per directory, one shard per worker."""

import pickle
from pathlib import Path

from inverted_index_gcp import InvertedIndex, TF_MASK, _open, get_bucket


def field_directory(root, field):
    if field not in ("body", "title", "anchor"):
        raise ValueError(f"Unknown field: {field}")
    return str(Path(root) / field)


def write_shard(root, field, shard_id, terms, bucket_name=None):
    """Write (term, sorted postings) pairs. Each term belongs to one shard."""
    directory = field_directory(root, field)
    if bucket_name is None:
        Path(directory).mkdir(parents=True, exist_ok=True)
    stats = {}

    def checked_terms():
        for term, postings in terms:
            if term in stats:
                raise ValueError(f"Duplicate term in shard: {term}")
            previous_id = -1
            total = 0
            for doc_id, tf in postings:
                if not previous_id < doc_id < 2**32:
                    raise ValueError(f"Invalid or unsorted article ID for {term}: {doc_id}")
                if not 1 <= tf <= TF_MASK or (field != "body" and tf != 1):
                    raise ValueError(f"Invalid {field} frequency for {term}: {tf}")
                previous_id = doc_id
                total += tf
            if total:
                stats[term] = (len(postings), total)
                yield term, postings

    InvertedIndex.write_a_posting_list((shard_id, checked_terms()), directory, bucket_name)
    bucket = get_bucket(bucket_name) if bucket_name else None
    path = Path(directory) / f"{shard_id}_stats.pkl"
    with _open(str(path), "wb", bucket) as output:
        pickle.dump(stats, output)
    return shard_id


def finish_index(root, field, shard_ids, bucket_name=None):
    """Merge per-shard metadata after all workers finish. Return the staff index."""
    directory = field_directory(root, field)
    bucket = get_bucket(bucket_name) if bucket_name else None
    index = InvertedIndex()
    for shard_id in shard_ids:
        prefix = str(Path(directory) / str(shard_id))
        with _open(prefix + "_stats.pkl", "rb", bucket) as source:
            stats = pickle.load(source)
        with _open(prefix + "_posting_locs.pickle", "rb", bucket) as source:
            locations = pickle.load(source)
        if stats.keys() != locations.keys():
            raise ValueError(f"Inconsistent metadata for {field} shard {shard_id}")
        for term, (df, total) in stats.items():
            if term in index.df:
                raise ValueError(f"Term in multiple {field} shards: {term}")
            index.df[term] = df
            index.term_total[term] = total
            # The staff writer includes the build directory in each filename.
            # Store basenames so the same index can move from GCS to local disk.
            index.posting_locs[term] = [
                (Path(name).name, offset) for name, offset in locations[term]
            ]
    index.write_index(directory, "index", bucket_name)
    return index


class FieldIndex:
    """Open once at server startup. Look up one processed term at a time."""

    def __init__(self, root, field, bucket_name=None):
        self.directory = field_directory(root, field)
        self.bucket_name = bucket_name
        self.index = InvertedIndex.read_index(self.directory, "index", bucket_name)
        self.df = self.index.df

    def postings(self, term):
        return self.index.read_a_posting_list(self.directory, term, self.bucket_name)
