"""Assignment 3 GCP preprocessing, shared by index builders and query handlers."""

import hashlib
import re
from collections import Counter

# Frozen nltk.corpus.stopwords.words("english") for identical offline Spark and Flask use.
# Source: https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip
english_stopwords = frozenset("""
a about above after again against ain all am an and any are aren aren't as at be
because been before being below between both but by can couldn couldn't d did didn
didn't do does doesn doesn't doing don don't down during each few for from further had
hadn hadn't has hasn hasn't have haven haven't having he he'd he'll her here hers
herself he's him himself his how i i'd if i'll i'm in into is isn isn't it it'd it'll
it's its itself i've just ll m ma me mightn mightn't more most mustn mustn't my myself
needn needn't no nor not now o of off on once only or other our ours ourselves out over
own re s same shan shan't she she'd she'll she's should shouldn shouldn't should've so
some such t than that that'll the their theirs them themselves then there these they
they'd they'll they're they've this those through to too under until up ve very was
wasn wasn't we we'd we'll we're were weren weren't we've what when where which while
who whom why will with won won't wouldn wouldn't y you you'd you'll your you're yours
yourself yourselves you've
""".split())
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]

all_stopwords = english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

NUM_BUCKETS = 124


def token2bucket_id(token):
    digest = hashlib.blake2b(token.encode("utf8"), digest_size=5).hexdigest()
    return int(digest, 16) % NUM_BUCKETS


def tokenize(text):
    """Keep repeated tokens in their original order for body TF and query weights."""
    terms = (match.group() for match in RE_WORD.finditer(text.lower()))
    return [term for term in terms if term not in all_stopwords]


def word_count(text, id):
    """Keep the Assignment 3 Spark flatMap signature and output."""
    counts = Counter(tokenize(text))
    return [(term, (id, tf)) for term, tf in counts.items()]


def binary_terms(text, target_id):
    """Emit one posting per distinct term for a title or an incoming link."""
    return [(term, (target_id, 1)) for term in dict.fromkeys(tokenize(text))]
