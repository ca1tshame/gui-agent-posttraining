"""Local opt-in positive-only memory. No hidden context in prompts or arbitrary code replay."""

from __future__ import annotations
from contextlib import contextmanager
import hashlib, json, sqlite3, time, re
from pathlib import Path
from typing import NamedTuple
import unicodedata

_PERSON = "explicit"
_PUBLIC = "public_benchmark"


class Example(NamedTuple):
    goal: str
    title: str


def clean(value, limit=240):
    if not isinstance(value, str) or not value or len(value) > limit or not value.isprintable():
        raise ValueError("Visible, bounded text required")
    s = " ".join(unicodedata.normalize("NFKC", value).split())
    if not s or not s.isprintable() or len(s) > limit:
        raise ValueError("Bad text")
    return s


def tag(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def canonical(t):
    return re.sub(r"[\W_]+", "", clean(t).casefold())


def wordset(t):
    return set(re.findall("[a-z0-9]+|[\u3400-\u9fff]", clean(t).casefold()))


class Memory:
    """Separate files per scope. No auto-confirm, no hidden negative labels. Delete also invalidates fits.
    Writes require a visible confirmation, even when correcting an earlier entry.
    """

    def __init__(self, path, *, research=False):
        self.file = Path(path)
        if (
            self.file.is_symlink()
            or self.file.parent.is_symlink()
            or getattr(self.file.parent, "is_junction", lambda: False)()
        ):
            raise ValueError("Unsafe memory location")
        self.file.parent.mkdir(exist_ok=True, parents=True)
        self.kind = _PUBLIC if research else _PERSON
        with self.open() as db:
            db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('scope',?)", (self.kind,))
            db.execute("INSERT OR IGNORE INTO meta VALUES ('schema','1')")
            db.execute(
                "CREATE TABLE IF NOT EXISTS entries (seq INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT NOT NULL, item TEXT UNIQUE NOT NULL, body TEXT NOT NULL, tx TEXT UNIQUE NOT NULL, stamp INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS traces (seq INTEGER PRIMARY KEY AUTOINCREMENT, goal TEXT NOT NULL, case_id TEXT UNIQUE NOT NULL, trace TEXT NOT NULL, stamp INTEGER NOT NULL)"
            )

    @contextmanager
    def open(self):
        if self.file.is_symlink() or (self.file.exists() and self.file.stat().st_nlink > 1):
            raise ValueError("Unsafe memory target")
        db = sqlite3.connect(self.file, timeout=5)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA secure_delete=ON")
            db.execute("PRAGMA synchronous=FULL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
                    m = dict(db.execute("SELECT k,v FROM meta"))
                    if m != {"scope": self.kind, "schema": "1"}:
                        raise ValueError("Memory namespace mismatch")
                yield db
        finally:
            db.close()

    def confirm(self, topic, body, *, tx, consent=False, correct=False):
        if consent is not True:
            raise PermissionError("Explicit confirmation required")
        topic = clean(topic, 80)
        body = clean(body)
        key = canonical(body)
        if len(key) < 3:
            raise ValueError("No stable identity")
        tx = tag(clean(tx, 128))
        with self.open() as db:
            old = db.execute("SELECT topic,body FROM entries WHERE tx=?", (tx,)).fetchone()
            if old:
                if old != (topic, body):
                    raise ValueError("Conflicting confirmation")
                return False
            prior = db.execute("SELECT topic FROM entries WHERE item=?", (key,)).fetchone()
            if prior:
                if prior[0] == topic:
                    return False
                if correct is not True:
                    raise ValueError("Ambiguous label: explicitly correct or skip")
                db.execute("DELETE FROM entries WHERE item=?", (key,))
            db.execute(
                "INSERT INTO entries(topic,item,body,tx,stamp) VALUES (?,?,?,?,?)",
                (topic, key, body, tx, time.time_ns()),
            )
            return True

    def list(self, table="entries", limit=5000):
        if type(limit) != int or not 1 <= limit <= 20000:
            raise ValueError("Bad history limit")
        if table == "entries":
            sql = "SELECT seq,topic,body,stamp FROM entries ORDER BY seq DESC LIMIT ?"
        elif table == "traces":
            sql = "SELECT seq,goal,trace,stamp FROM traces ORDER BY seq DESC LIMIT ?"
        else:
            raise ValueError("Invalid kind")
        with self.open() as db:
            return list(reversed(db.execute(sql, (limit,)).fetchall()))

    def history(self, limit=5000):
        return [Example(topic, title) for _, topic, title, _ in self.list(limit=limit)]

    def forget(self, seq, *, table="entries", consent=False):
        if consent is not True:
            raise PermissionError("Explicit deletion required")
        if type(seq) != int or seq < 1 or table not in ("traces", "entries"):
            raise ValueError("Unknown item")
        with self.open() as db:
            return db.execute("DELETE FROM " + table + " WHERE seq=?", (seq,)).rowcount == 1

    def forget_all(self, *, consent=False):
        if consent is not True:
            raise PermissionError("Explicit deletion required")
        with self.open() as db:
            db.execute("DELETE FROM traces")
            db.execute("DELETE FROM entries")

    def record(self, goal, case_id, trace, *, consent=False):
        # Only a compressed, verified sequence of primitive names, not mouse positions or the target's contents.
        if consent is not True:
            raise PermissionError("Not confirmed")
        goal = clean(goal, 80)
        if not re.fullmatch(r"[0-9a-f]{64}", case_id):
            raise ValueError("Non-anonymous case")
        value = json.dumps(valid_trace(trace), separators=(",", ":"))
        with self.open() as db:
            prior = db.execute("SELECT goal,trace FROM traces WHERE case_id=?", (case_id,)).fetchone()
            if prior:
                if prior != (goal, value):
                    raise ValueError("Conflicting trace")
                return False
            db.execute(
                "INSERT INTO traces(goal,case_id,trace,stamp) VALUES(?,?,?,?)",
                (goal, case_id, value, time.time_ns()),
            )
            return True

    def plan(self, goal):
        """Count verified paths; only a whole previously observed sequence can be suggested.
        Two different, fully checked demonstrations required. Ties require manual resolution."""
        import collections

        goal = clean(goal, 80)
        entries = [
            tuple(valid_trace(json.loads(trace))) for _, g, trace, _ in self.list("traces") if g == goal
        ]
        counts = collections.Counter(entries)
        if not counts:
            return None
        path, hits = counts.most_common(1)[0]
        if hits < 2 or 3 * hits < 2 * len(entries) or sum(c == hits for c in counts.values()) > 1:
            return None
        return dict(
            steps=list(path), support=hits, total=len(entries), id=tag([goal, sorted(counts.items())])
        )


# Only declarative capabilities. No free-form commands, model-selected file paths, or background jobs.
def valid_trace(trace):
    if type(trace) != list or not 2 <= len(trace) <= 6 or any(type(x) != str for x in trace):
        raise ValueError("Bad trajectory")
    if trace[0] not in {"paper", "metric", "lesson", "manual", "review"} or trace[-1] != "verify":
        raise ValueError("Missing source or verification")
    rest = trace[1:-1]
    allowed = {
        "paper": {"note", "ris", "writer"},
        "metric": {"note", "calc", "writer"},
        "lesson": {"note", "writer"},
        "manual": {"note", "writer"},
        "review": {"ris", "writer"},
    }
    if not rest or len(set(rest)) != len(rest) or not set(rest) <= allowed[trace[0]]:
        raise ValueError("Unapproved trajectory")
    return list(trace)


def lexical(title_list, keywords):
    terms = wordset(keywords)
    hist = [len(terms & wordset(t)) for t in title_list]
    if len(hist) != 4:
        raise ValueError("Four visible cards")
    best = max(hist)
    return dict(pick=(1 + hist.index(best) if best and hist.count(best) == 1 else 0), scores=hist)


class Ranker:
    """Strong non-visual control. Fit only earlier confirmations; no choice exposed to the VLM."""

    def __init__(self, history):
        from sklearn.pipeline import FeatureUnion
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.labels = [e.goal for e in history]
        self.fingerprint = tag(history)
        self.titles = [e.title for e in history]
        if len(set(map(canonical, self.titles))) != len(history):
            raise ValueError("Duplicate memory")
        self.vector = None
        self.clf = None
        if not history:
            return
        self.vector = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"),
                ),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        self.x = self.vector.fit_transform(self.titles)
        if len(set(self.labels)) >= 2:
            self.clf = LogisticRegression(
                C=4, class_weight="balanced", max_iter=600, random_state=50421
            ).fit(self.x, self.labels)

    def predict(self, topic, texts):
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        if len(texts) != 4 or any(not canonical(s) for s in texts):
            raise ValueError("Cannot ground OCR")

        def pick(values):
            if not values:
                return 0
            if not np.isfinite(values).all():
                raise ValueError("Bad score")
            return (
                1 + int(np.argmax(values))
                if max(values) - min(values) > 1e-8 and values.count(max(values)) == 1
                else 0
            )

        scores = []
        nn = []
        if self.vector is not None and topic in self.labels:
            y = self.vector.transform(texts)
            ix = np.flatnonzero(np.array(self.labels) == topic)
            nn = cosine_similarity(y, self.x[ix]).max(axis=1).tolist()
            if self.clf is not None:
                scores = self.clf.predict_proba(y)[:, list(self.clf.classes_).index(topic)].tolist()
        return dict(
            tfidf=pick(scores) or pick(nn),
            nearest=pick(nn),
            scores=scores,
            cosine=nn,
            n=len(self.labels),
            support=self.labels.count(topic),
            history=self.fingerprint,
        )


def need_teacher(student, text):
    if type(student) != int or not 1 <= student <= 4 or type(text) != int or not 0 <= text <= 4:
        raise ValueError("Bad arm")
    return student != text


def combine(student, text, teacher=None):
    if need_teacher(student, text):
        if teacher is None:
            return 0
        if type(teacher) != int or teacher not in range(1, 5):
            raise ValueError("Bad review")
        return teacher
    if teacher is not None:
        raise ValueError("Unnecessary review")
    return student
