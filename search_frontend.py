import math
from collections import Counter
from flask import Flask, request, jsonify
import pickle
from pathlib import Path
from tokenizer import tokenize
from stemming_tokenizer import tokenize as stemmed_tokenize
from shared_index import FieldIndex
from collections import defaultdict
import os

# basic tokenizer
INDEX_ROOT = Path("indexes/demo") #need to change later

#load indexes first:
body_index = FieldIndex(str(INDEX_ROOT), "body")
title_index = FieldIndex(str(INDEX_ROOT), "title")
anchor_index = FieldIndex(str(INDEX_ROOT), "anchor")

# load title dict and norms dict
with open(INDEX_ROOT / "titles.pkl", "rb") as f:
    titles = pickle.load(f)

with open(INDEX_ROOT / "body_norms.pkl", "rb") as f:
    body_norms = pickle.load(f)

N = len(titles)

# load pageRank and pageViews if exists:
pagerank_path = INDEX_ROOT / "pagerank.pkl"
pagerank = pickle.load(open(pagerank_path, "rb")) if pagerank_path.exists() else {}

pageviews_path = INDEX_ROOT / "pageviews.pkl"
pageviews = pickle.load(open(pageviews_path, "rb")) if pageviews_path.exists() else {}

#stemmed tokenized now:
STEMMED_INDEX_ROOT = Path("indexes/demo_stemmed")

body_index_stemmed = FieldIndex(str(STEMMED_INDEX_ROOT), "body")
title_index_stemmed = FieldIndex(str(STEMMED_INDEX_ROOT), "title")
anchor_index_stemmed = FieldIndex(str(STEMMED_INDEX_ROOT), "anchor")

with open(STEMMED_INDEX_ROOT / "titles.pkl", "rb") as f:
    titles_stemmed = pickle.load(f)

with open(STEMMED_INDEX_ROOT / "body_norms.pkl", "rb") as f:
    body_norms_stemmed = pickle.load(f)

N_stemmed = len(titles_stemmed)

pagerank_path_stemmed = STEMMED_INDEX_ROOT / "pagerank.pkl"
pagerank_stemmed = pickle.load(open(pagerank_path_stemmed, "rb")) if pagerank_path_stemmed.exists() else {}

pageviews_path_stemmed = STEMMED_INDEX_ROOT / "pageviews.pkl"
pageviews_stemmed = pickle.load(open(pageviews_path_stemmed, "rb")) if pageviews_path_stemmed.exists() else {}

class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

def calc_tfidf_cosine(tokenized_q, index, norms, N_docs): # helper function
    """Calculates TF-IDF cosine similarity scores between a tokenized query and documents."""
    if not tokenized_q:
        return {}

    # calculate query weights & norm
    q_tf = Counter(tokenized_q)
    q_idf = {}
    q_weights = {}
    q_norm_sq = 0.0
    for term, tf in q_tf.items():
        df = index.df.get(term, 0)
        if df == 0:
            continue
        idf = math.log10(N_docs / df)
        q_idf[term] = idf
        w_q = tf * idf
        q_weights[term] = w_q
        q_norm_sq += w_q ** 2

    query_norm = math.sqrt(q_norm_sq)
    if query_norm == 0:
        return {}

    # dot product
    dot_scores = defaultdict(float)
    for term, weight in q_weights.items():
        postings = index.postings(term)
        idf = q_idf[term]
        for doc_id, doc_tf in postings:
            w_d = doc_tf * idf
            dot_scores[doc_id] += w_d * weight

    # cosine similarity
    cos_sim = {}
    for doc_id, doc_score in dot_scores.items():
        doc_norm = norms.get(doc_id, 0)
        if doc_norm == 0:
            continue
        cos_sim[doc_id] = doc_score / (doc_norm * query_norm)

    return cos_sim


# helper function for search title and search anchor:
def calc_binary_field_scores(tokenized_q, index):
    """Returns {doc_id: normalized_score} based on distinct matching query terms."""
    unique_terms = set(tokenized_q)
    if not unique_terms:
        return {}

    counts = defaultdict(int)
    for term in unique_terms:
        postings = index.postings(term)
        doc_ids = {doc_id for doc_id, _ in postings}
        for doc_id in doc_ids:
            counts[doc_id] += 1

    num_unique = len(unique_terms)
    return {doc_id: count / num_unique for doc_id, count in counts.items()}


#TODO:
@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    tokenized_q = stemmed_tokenize(query)
    if not tokenized_q: return jsonify(res)
    body_scores = calc_tfidf_cosine(tokenized_q, body_index_stemmed, body_norms_stemmed, N_stemmed)
    title_scores = calc_binary_field_scores(tokenized_q, title_index_stemmed)
    anchor_scores = calc_binary_field_scores(tokenized_q, anchor_index_stemmed)

    # all relevant doc_ids:
    candidates = set(body_scores.keys()) | set(title_scores.keys()) | set(anchor_scores.keys())
    if not candidates:
        return jsonify(res)

    # find max values for normalization
    max_pr = max((pagerank_stemmed.get(doc_id, 0.0) for doc_id in candidates), default=0.0)
    max_pv = max((math.log1p(pageviews_stemmed.get(doc_id, 0)) for doc_id in candidates), default=0.0)

    # define weight (may change later)
    w_body = 0.40
    w_title = 0.30
    w_anchor = 0.15
    w_pr = 0.075
    w_pv = 0.075

    final_scores = {}
    for doc_id in candidates:
        # get score for each document
        b_score = body_scores.get(doc_id, 0.0)
        t_score = title_scores.get(doc_id, 0.0)
        a_score = anchor_scores.get(doc_id, 0.0)

        # normalize scores
        pr_norm = (pagerank_stemmed.get(doc_id, 0.0) / max_pr) if max_pr > 0 else 0.0
        pv_norm = (math.log1p(pageviews_stemmed.get(doc_id, 0)) / max_pv) if max_pv > 0 else 0.0

        # calculation of weight
        final_scores[doc_id] = (
                w_body * b_score +
                w_title * t_score +
                w_anchor * a_score +
                w_pr * pr_norm +
                w_pv * pv_norm
        )

    # sort & return first 100
    ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:100]
    res = [(str(doc_id), titles_stemmed.get(doc_id, "")) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    tokenized_q = tokenize(query)
    if not tokenized_q: return jsonify(res)
    # sort and return tuples of the first 100
    scores = calc_tfidf_cosine(tokenized_q, body_index, body_norms, N)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:100] #sort by score
    res = [(str(doc_id), titles.get(doc_id, "")) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    tokenized_q = tokenize(query)
    title_scores = calc_binary_field_scores(tokenized_q, title_index)
    ranked = sorted(title_scores.items(), key=lambda x: x[1], reverse=True)
    res = [(str(doc_id), titles.get(doc_id, "")) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    tokenized_q = tokenize(query)
    anchor_scores = calc_binary_field_scores(tokenized_q, anchor_index)
    ranked = sorted(anchor_scores.items(), key=lambda x: x[1], reverse=True)
    res = [(str(doc_id), titles.get(doc_id, "")) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)



@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
