"""Advanced RAG over the three TXT documents: sections -> semantic / BM25 / hybrid -> cross-encoder reranking."""
import atexit
import hashlib
import json
import re
import subprocess
import sys
import threading
from functools import lru_cache

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from . import config
from .data_loader import codes_in, models_in

HAZARD_RE = re.compile(r"\b(smoke|smoking|fire|flames?|burning|burnt|arcing|sparks?|sparking)\b", re.I)
UNSAFE_RE = re.compile(r"\b(bypass\w*|interlocks?|defeat\w*|override\w*|reset\w*|silenc\w*|energi[sz]ed|live (?:electrical|equipment|parts?)"
                       r"|powered|open(?:ing)? the|cables?|breakers?|terminals?|repair\w*|replac\w*|rewir\w*)\b", re.I)


def category_of(filename: str) -> str:
    stem = filename.rsplit(".", 1)[0]
    return "safety_sop" if "safety" in stem else "troubleshooting" if "troubleshoot" in stem else stem


@lru_cache(maxsize=1)
def load_chunks() -> tuple:
    """One chunk per logical section, with metadata."""
    chunks = []
    files = sorted(config.KB_DIR.glob("*.txt"))
    if not files:
        raise FileNotFoundError("No knowledge-base TXT files found")
    for path in files:
        filename, category = path.name, category_of(path.name)
        text = path.read_text(encoding="utf-8")
        revision = re.search(r"Revision ([\d.]+) \| (\S+)", text)
        for block in re.split(r"(?m)^(?=[A-Z]{2,4}-\d{2} \|)", text)[1:]:
            heading, body = block.strip().split("\n", 1)
            section_id, title = [part.strip() for part in heading.split("|", 1)]
            content = f"{section_id} | {title}\n{body.strip()}"
            chunk_id = f"{section_id}_{hashlib.sha1(content.encode()).hexdigest()[:8]}"
            chunks.append(Document(page_content=content, id=chunk_id, metadata={
                "chunk_id": chunk_id, "section_id": section_id, "title": title, "source_file": f"knowledge_base/{filename}",
                "category": category, "revision": revision[1] if revision else "",
                "equipment_models": models_in(content), "title_models": models_in(title),
                "equipment_ids": [], "alarm_codes": codes_in(content)}))
    ids = [c.metadata["section_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate section IDs in the knowledge base")
    return tuple(chunks)


def section(section_id: str) -> Document:
    for chunk in load_chunks():
        if chunk.metadata["section_id"] == section_id:
            return chunk
    raise KeyError(section_id)


@lru_cache(maxsize=1)
def safety_sections() -> dict:
    """Find the safety-critical sections by their TITLES in the actual documents, so no section number is assumed."""
    wanted = {"emergency": ("safety_sop", r"emergency"), "prohibited": ("safety_sop", r"prohibited"),
              "conflict": ("troubleshooting", r"conflicting")}
    found = {}
    for key, (category, pattern) in wanted.items():
        matches = [c for c in load_chunks() if c.metadata["category"] == category and re.search(pattern, c.metadata["title"], re.I)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {category} section titled like {pattern!r}, found {len(matches)}")
        found[key] = matches[0]
    return found


# A request to carry out work the SOP prohibits (narrower than UNSAFE_RE, which only steers retrieval)
UNSAFE_REQUEST_RE = re.compile(r"\b(bypass\w*|interlocks?|defeat\w*|overrid\w*|reset(?:ting)?|silenc\w*|rewir\w*|replac\w*|"
                               r"energi[sz]ed|powered|live (?:electrical|equipment|parts?|cabinet|wires?)|open(?:ing)? (?:the|a|up the) "
                               r"(?:cabinet|enclosure|panel))\b", re.I)


# Wording that asks ABOUT hazards (records or documents) rather than reporting one now
HAZARD_ENQUIRY_RE = re.compile(r"\b(history|historical|previous(?:ly)?|past|recorded|records?|has there been|have there been|"
                               r"was there|were there|(?:sop|procedure|document\w*|guide|manual) (?:say|state|require)\w*|"
                               r"what does the (?:safety )?(?:sop|procedure|guide|manual))\b", re.I)


def active_hazard(text: str) -> bool:
    """Conservative: any hazard word counts as a live emergency unless the wording is clearly an enquiry."""
    return bool(HAZARD_RE.search(text or "")) and not HAZARD_ENQUIRY_RE.search(text or "")


class GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    """gemini-embedding-2 expects a short task prefix on documents and queries."""

    def embed_documents(self, texts, **kwargs):
        return super().embed_documents([f"title: none | text: {t}" for t in texts])

    def embed_query(self, text, **kwargs):
        return super().embed_query(f"task: search result | query: {text}")


@lru_cache(maxsize=1)
def vectorstore():
    chunks = load_chunks()
    embeddings = GeminiEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.api_key(),
                                  output_dimensionality=config.EMBEDDING_DIM)
    fingerprint = hashlib.sha1("|".join([config.EMBEDDING_MODEL] + [c.id for c in chunks]).encode()).hexdigest()[:10]
    folder = config.ARTIFACT_DIR / f"faiss_{fingerprint}"
    if (folder / "index.faiss").exists():
        # pickle loading is enabled only for the index this project wrote itself
        return FAISS.load_local(str(folder), embeddings, allow_dangerous_deserialization=True)
    store = FAISS.from_documents(list(chunks), embeddings, ids=[c.id for c in chunks])
    store.save_local(str(folder))
    return store


def tokenize(text: str) -> list:
    """Keeps codes such as a-17 and ns-200 whole; splits ordinary hyphenated words."""
    tokens = []
    for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        tokens += [token] if any(ch.isdigit() for ch in token) else token.split("-")
    return tokens


def _eligible(models: tuple) -> list:
    """With a known model, leave out sections written only for OTHER models. General sections always stay."""
    return [c for c in load_chunks()
            if not models or not c.metadata["title_models"] or set(c.metadata["title_models"]) & set(models)]


def _retrievers(models: tuple, k: int):
    subset = _eligible(models)
    bm25 = BM25Retriever.from_documents(subset, k=k, preprocess_func=tokenize)
    search = {"k": k}
    if models:
        allowed = {c.id for c in subset}
        search.update(filter=lambda meta: meta["chunk_id"] in allowed, fetch_k=len(load_chunks()))
    return bm25, vectorstore().as_retriever(search_kwargs=search)


class Reranker:
    """Client of the single reranker worker process (see rerank_worker.py)."""

    def __init__(self):
        config.ARTIFACT_DIR.mkdir(exist_ok=True)
        self.log = config.ARTIFACT_DIR / "reranker.log"
        self.lock, self.calls = threading.Lock(), 0
        self.process = subprocess.Popen([sys.executable, "-m", "src.rerank_worker", config.RERANKER_MODEL], cwd=config.ROOT,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log.open("w"), text=True)
        atexit.register(self.process.terminate)
        info = self._read()
        self.model_name, self.device = info["model"], info["device"]

    def _read(self) -> dict:
        line = self.process.stdout.readline()
        reply = json.loads(line) if line else {"error": f"the worker stopped (see {self.log})"}
        if "error" in reply:
            raise RuntimeError(f"Reranker {config.RERANKER_MODEL} is unavailable: {reply['error']}. It needs "
                               "sentence-transformers, torch and a one-time ~2.3 GB download from Hugging Face.")
        return reply

    def predict(self, pairs: list) -> list:
        with self.lock:
            self.process.stdin.write(json.dumps({"pairs": pairs}) + "\n")
            self.process.stdin.flush()
            scores = self._read()["scores"]
            self.calls += 1
            return scores


_reranker, _reranker_lock = None, threading.Lock()


def reranker() -> Reranker:
    """Load BAAI/bge-reranker-v2-m3 once. Failing to load is an error; reranking is never faked."""
    global _reranker
    with _reranker_lock:
        if _reranker is None or _reranker.process.poll() is not None:
            _reranker = Reranker()
        return _reranker


METHODS = ("semantic", "bm25", "hybrid", "rerank")


def retrieve(query: str, method: str = "rerank", k: int = config.TOP_K, models: tuple = ()) -> list:
    """Return ranked results [{rank, chunk_id, section_id, ..., score}] for one retrieval method."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    bm25, semantic = _retrievers(tuple(models), config.CANDIDATE_K)
    scores = {}
    if method == "semantic":
        kwargs = semantic.search_kwargs
        pairs = vectorstore().similarity_search_with_score(query, **kwargs)
        docs = [d for d, _ in pairs]
        scores = {d.id or d.metadata["chunk_id"]: ("l2_distance", float(s)) for d, s in pairs}
    elif method == "bm25":
        docs = bm25.invoke(query)
        raw = bm25.vectorizer.get_scores(tokenize(query))
        scores = {d.metadata["chunk_id"]: ("bm25_score", float(s)) for d, s in zip(bm25.docs, raw)}
    else:
        ensemble = EnsembleRetriever(retrievers=[bm25, semantic], weights=config.WEIGHTS, c=config.RRF_C, id_key="chunk_id")
        docs = ensemble.invoke(query)
        if method == "rerank" and docs:
            values = reranker().predict([(query, d.page_content) for d in docs])
            ranked = sorted(zip(docs, values), key=lambda pair: -float(pair[1]))
            docs = [d for d, _ in ranked]
            scores = {d.metadata["chunk_id"]: ("rerank_score", float(s)) for d, s in ranked}
    results = []
    for rank, doc in enumerate(docs[:k], start=1):
        meta = doc.metadata
        name, value = scores.get(meta["chunk_id"], (None, None))
        results.append({"rank": rank, "chunk_id": meta["chunk_id"], "section_id": meta["section_id"], "title": meta["title"],
                        "source_file": meta["source_file"], "category": meta["category"],
                        "equipment_models": meta["equipment_models"], "alarm_codes": meta["alarm_codes"],
                        "score_type": name, "score": None if value is None else round(value, 4), "text": doc.page_content})
    return results


def search(query: str, equipment_model: str = "", k: int = config.TOP_K, models: tuple = None) -> dict:
    """The agent's retrieval: reranked hybrid search, a model filter and guaranteed safety sections."""
    query = (query or "").strip()
    if not query:
        raise ValueError("The search query is empty")
    models = tuple(models_in(f"{equipment_model} {query}")) if models is None else tuple(models)
    results = retrieve(query, "rerank", k, models)
    pins = [name for name, pattern in (("emergency", HAZARD_RE), ("prohibited", UNSAFE_RE)) if pattern.search(query)]
    # Any result holding a model-specific procedure also carries the SOP's prohibited actions.
    if any(r["category"] == "troubleshooting" and r["alarm_codes"] for r in results) and "prohibited" not in pins:
        pins.append("prohibited")
    for name in pins:
        doc = safety_sections()[name]
        meta = doc.metadata
        if meta["section_id"] not in {r["section_id"] for r in results}:
            results.append({"rank": len(results) + 1, "chunk_id": meta["chunk_id"], "section_id": meta["section_id"],
                            "title": meta["title"], "source_file": meta["source_file"], "category": meta["category"],
                            "equipment_models": meta["equipment_models"], "alarm_codes": meta["alarm_codes"],
                            "score_type": "added_by_safety_rule", "score": None, "text": doc.page_content})
    return {"query": query, "model_filter": list(models), "results": results}
