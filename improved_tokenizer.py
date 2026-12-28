import re
from nltk.stem.porter import PorterStemmer
from tokenizer import all_stopwords

stemmer = PorterStemmer()

# find numbers with ',':
RE_NUM_COMMA = re.compile(r'(?<=\d),(?=\d)')

# find 's in the end of words:
RE_POSSESSIVE = re.compile(r"'s\b")

# regular expression of words or numbers without ',':
RE_WORD = re.compile(r"\b\d+(?:\.\d+)?\b|[\#\@\w]\w{2,24}", re.UNICODE)


def tokenize(text):
    text = text.lower()
    # remove all unnecessary signs
    text = RE_NUM_COMMA.sub('', text)
    text = RE_POSSESSIVE.sub('', text)
    text = text.replace('-', ' ')

    tokens = []
    for match in RE_WORD.finditer(text):
        token = match.group()
        if token in all_stopwords:
            continue
        # not stemming numbers
        if token.replace('.', '').isdigit():
            tokens.append(token)
        else:
            tokens.append(stemmer.stem(token))
    return tokens