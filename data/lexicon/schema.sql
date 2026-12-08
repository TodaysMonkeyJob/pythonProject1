-- L1 (TOD-63) danger-word lexicon, master copy (data/lexicon/danger_words.sqlite, modules/audio/lexicon_store.py).
-- One row per lemma (or lemma sequence for a phrase) and language. S = the official severity level of the signalled
-- event (rules 1–6 of TOD-63, data/lexicon/taxonomy.yaml), I = NRC emotion intensity, degree = α·S + (1 − α)·I at
-- α = 0.5 (the runtime recomputes it with lexicon.alpha / lexicon.levels).
CREATE TABLE IF NOT EXISTS entries (
    id            INTEGER PRIMARY KEY,
    lemma         TEXT    NOT NULL,
    lang          TEXT    NOT NULL CHECK (lang IN ('uk', 'en')),
    category      TEXT    NOT NULL,
    axis          TEXT    NOT NULL CHECK (axis IN ('medical', 'crime', 'civil', 'help', 'none')),
    official_code TEXT    NOT NULL,
    event_level   TEXT    NOT NULL CHECK (event_level IN ('L', 'M', 'H', 'HH')),
    rule          INTEGER NOT NULL CHECK (rule BETWEEN 1 AND 6),
    level         TEXT    NOT NULL CHECK (level IN ('L', 'M', 'H', 'HH')),
    s             REAL    NOT NULL CHECK (s IN (0.25, 0.5, 0.75, 1.0)),
    i             REAL    NOT NULL CHECK (i BETWEEN 0 AND 1),
    i_source      TEXT    NOT NULL,
    degree        REAL    NOT NULL CHECK (degree BETWEEN 0 AND 1),
    is_phrase     INTEGER NOT NULL CHECK (is_phrase IN (0, 1)),
    shout         INTEGER NOT NULL DEFAULT 0 CHECK (shout IN (0, 1)),   -- counts only in a loud fragment (lexicon.shout_db)
    written       TEXT    NOT NULL,            -- the word as written in the taxonomy / on the dashboard
    gloss         TEXT    NOT NULL DEFAULT '', -- checked English translation of a Ukrainian entry (NRC lookup)
    sources       TEXT    NOT NULL CHECK (sources <> ''),
    note          TEXT    NOT NULL DEFAULT '',
    contexts      TEXT    NOT NULL DEFAULT '', -- objects the category is typical for (warehouse, school, …); a word counts everywhere
    reviewed_by   TEXT    NOT NULL DEFAULT '',
    added_at      TEXT    NOT NULL,
    version       INTEGER NOT NULL,
    UNIQUE (lemma, lang, shout)
);

-- Every inflected form of an entry lemma (kind 0) and of the words of phrases (kind 1, so that a phrase is matched on
-- lemmas); generated with pymorphy3 (uk) / lemminflect (en) when the entry is added, so readers need no lemmatiser.
-- kind 2 = a form of the lemma that is also a common other word (taxonomy `exclude`, «ніж» = than): never a match.
CREATE TABLE IF NOT EXISTS forms (
    form  TEXT    NOT NULL,
    lemma TEXT    NOT NULL,
    lang  TEXT    NOT NULL,
    kind  INTEGER NOT NULL CHECK (kind IN (0, 1, 2)),
    PRIMARY KEY (form, lemma, lang, kind)
);

CREATE TABLE IF NOT EXISTS history (
    version INTEGER NOT NULL,
    at      TEXT    NOT NULL,
    action  TEXT    NOT NULL,                  -- seed | add | update | delete
    lemma   TEXT    NOT NULL,
    lang    TEXT    NOT NULL,
    by      TEXT    NOT NULL,
    before  TEXT,
    after   TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
