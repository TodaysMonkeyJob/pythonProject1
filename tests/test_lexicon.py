"""L1 (TOD-63): danger-word lexicon UK + EN — content rules, lookup, phrases, hot reload, the store."""
import csv
import os

import pytest

from modules.audio.keywords import DangerWords
from modules.audio.lexicon import LEVELS, Lexicon, read_seed
from modules.audio.lexicon_store import LexiconStore, level_of

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = os.path.join(REPO, "data", "lexicon")
SCHEMA = os.path.join(SEED, "schema.sql")


@pytest.fixture(scope="module")
def rows():
    with open(os.path.join(SEED, "danger_words.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def lexicon():
    return Lexicon.load(db=None, seed=SEED)


# --- content ---------------------------------------------------------------------------------------------------------

def test_size_per_language(rows):
    for lang in ("uk", "en"):
        mine = [r for r in rows if r["lang"] == lang]
        assert sum(r["is_phrase"] == "0" for r in mine) >= 300, lang
        assert sum(r["is_phrase"] == "1" for r in mine) >= 100, lang


def test_every_entry_is_graded_and_sourced(rows):
    for r in rows:
        assert float(r["s"]) in (0.25, 0.5, 0.75, 1.0) and float(r["s"]) == LEVELS[r["level"]], r     # never 0
        assert r["level"] == level_of(r["event_level"], int(r["rule"])), r
        assert 1 <= int(r["rule"]) <= 6 and r["axis"] in ("medical", "crime", "civil", "help", "none")
        assert r["official_code"].strip() and r["sources"].strip() and r["i_source"].strip()
        assert 0 <= float(r["i"]) <= 1 and float(r["degree"]) == pytest.approx((float(r["s"]) + float(r["i"])) / 2,
                                                                               abs=1e-4)


def test_rules_of_the_issue(rows):
    level = {(r["lemma"], r["lang"]): r["level"] for r in rows}
    assert level[("пожежа", "uk")] == "HH" and level[("дим", "uk")] == "H"                 # event vs sign (rule 3)
    assert level[("вбити", "uk")] == "H" and level[("вбивати", "uk")] == "HH"              # threat vs act
    assert level[("допомогти", "uk")] == "H" and level[("рятувати", "uk")] == "H"          # rule 4
    assert level[("тікати", "uk")] == "L" and level[("ховатися", "uk")] == "L"             # rule 5
    assert level[("ніж", "uk")] == "H" and level[("knife", "en")] == "H"                   # rule 6
    assert level[("поранений", "uk")] == "H" and level[("бити", "uk")] == "H"              # rule 2


# --- lookup ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, lemma", [("Там пожежею все охопило", "пожежа"), ("Рятуйте!", "рятувати"),
                                         ("пожежі", "пожежа"), ("ножем", "ніж"), ("killed", "kill"),
                                         ("He was stabbing", "stab")])
def test_inflected_forms_are_found(lexicon, text, lemma):
    assert lemma in [m["entry"] for m in lexicon.score(text)["matches"]]


@pytest.mark.parametrize("text, phrase", [("Швидко викличте швидку!", "викликати швидка"),
                                          ("хтось вліз у квартиру", "хтось влізти"),
                                          ("у нього ніж", "у він ніж"), ("Somebody call the police", "call the police"),
                                          ("he's not breathing", "not breathing")])
def test_phrases_are_found(lexicon, text, phrase):
    kinds = {m["entry"]: m["kind"] for m in lexicon.score(text)["matches"]}
    assert kinds.get(phrase) == "phrase", kinds


@pytest.mark.parametrize("text", ["Бляха-муха, знову дощ", "fuck this shit", "ти дурень", "what the hell, man",
                                  "краще ніж учора", "мені рано вставати", "я плачу за світло"])
def test_obscene_and_ordinary_words_are_not_danger(lexicon, text):
    assert lexicon.score(text)["matches"] == []


def test_short_shout_outweighs_a_word_in_a_long_calm_sentence(lexicon):
    shout = lexicon.score("Пожежа!")
    calm = lexicon.score("Ми вчора довго говорили про те, що колись давно на складі була пожежа, але все гаразд")
    assert shout["t_basic"] > calm["t_basic"] and shout["t_weighted"] > calm["t_weighted"]
    assert shout["exclaimed"] and not calm["exclaimed"]


def test_degree_follows_alpha_and_levels():
    half = Lexicon.load(db=None, seed=SEED).score("вибух")["t_weighted"]
    s_only = Lexicon.load(db=None, seed=SEED, alpha=1.0).score("вибух")["t_weighted"]
    spaced = Lexicon.load(db=None, seed=SEED, alpha=1.0, levels={"L": 0.1, "M": 0.4, "H": 0.7, "HH": 1.0})
    assert s_only == 1.0 and half < 1.0 and spaced.score("тікайте")["t_weighted"] == 0.1


def test_negation_is_off_by_default_and_lowers_the_degree():
    plain = Lexicon.load(db=None, seed=SEED).score("це не пожежа")
    negated = Lexicon.load(db=None, seed=SEED, negation=True).score("це не пожежа")
    assert negated["t_weighted"] == pytest.approx(plain["t_weighted"] * 0.3, abs=1e-3)
    assert negated["matches"][0]["negated"] and negated["n_danger"] == pytest.approx(0.3)


def test_v1_grades_keep_the_a4_scale():
    words = DangerWords.load({"db": None})
    assert words.grade("пожежа")[0] == 1.0 and words.grade("допоможіть")[0] == 0.7
    assert words.grade("тікайте")[0] == 0.4 and words.grade("добрий день")[0] == 0.0


def test_seed_matches_the_lookup_structures(lexicon):
    entries, forms, version = read_seed(SEED)
    assert version == "seed" and len(lexicon) == len(entries)
    assert all(kind in (0, 1, 2) for _, _, kind in forms)


# --- store and hot reload --------------------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_store_add_is_seen_without_restart(tmp_path):
    db = str(tmp_path / "lexicon.sqlite")
    store = LexiconStore(db, SCHEMA, seed=SEED)
    assert store.version() == 1
    clock = Clock()
    reader = Lexicon.load(db=db, seed=SEED, reload_sec=2, clock=clock)
    assert reader.score("пожежогасник зламався")["matches"] == []
    entry = store.add("пожежогасник", "uk", "fire_sign", source="test: operator", by="admin", gloss="extinguisher")
    assert entry["level"] == "H" and entry["s"] == 0.75 and entry["is_phrase"] == 0
    assert reader.score("пожежогасник зламався")["matches"] == []            # not checked yet (reload_sec)
    clock.t = 3
    found = reader.score("де пожежогасники?")["matches"]                      # a form of the new lemma
    assert found and found[0]["entry"] == "пожежогасник" and reader.version == "2"
    phrase = store.add("горить проводка", "uk", "fire", source="test", by="admin")
    assert phrase["is_phrase"] == 1 and phrase["lemma"] == "горіти проводка"
    clock.t = 6
    assert "горіти проводка" in [m["entry"] for m in reader.score("Горить проводка!")["matches"]]
    updated = store.update(entry["id"], "admin", level="HH", note="test")
    assert updated["s"] == 1.0 and store.version() == 4
    store.delete(entry["id"], "admin")
    clock.t = 9
    assert reader.score("пожежогасник")["matches"] == []
    assert [h["action"] for h in store.history(10)] == ["delete", "update", "add", "add", "seed"]


def test_store_rejects_bad_entries(tmp_path):
    store = LexiconStore(str(tmp_path / "x.sqlite"), SCHEMA, seed=SEED)
    with pytest.raises(ValueError):
        store.add("пожежа", "uk", "fire", source="dup", by="a")                # already there
    with pytest.raises(ValueError):
        store.add("слово", "uk", "fire", source="", by="a")                    # no source
    with pytest.raises(ValueError):
        store.add("слово", "uk", "no_such_category", source="x", by="a")
    with pytest.raises(ValueError):
        store.add("слово", "de", "fire", source="x", by="a")


def test_store_export_round_trip(tmp_path):
    store = LexiconStore(str(tmp_path / "x.sqlite"), SCHEMA, seed=SEED)
    out = tmp_path / "seed"
    entries, forms = store.export_seed(str(out))
    assert entries == len(read_seed(SEED)[0]) and forms == len(read_seed(SEED)[1])
    assert len(Lexicon.load(db=None, seed=str(out))) == entries


# --- objects (TOD-63 extension): life threats typical of each object ---------------------------------------------

@pytest.mark.parametrize("text, entry, level", [
    ("Навантажувач наїхав на Петра", "навантажувач наїхати", "H"),          # warehouse
    ("Школу замінували, всі на вихід", "школа замінувати", "H"),            # school
    ("Код синій у третій палаті", "код синій", "HH"),                       # hospital
    ("Він відібрав пістолет у чергового", "відібрати пістолет", "HH"),      # police
    ("Мейдей, пожежник у пастці", "пожежник у пастка", "HH"),               # fire station
    ("Мене збила машина", "збити машина", "H"),                             # street
    ("Чоловік мене б'є", "чоловік мен бити", "H"),        # home (pymorphy reads «мене» as «мен»; the same both ways)
    ("Forklift hit a worker", "forklift hit", "H"),
    ("my child is missing", "my child be missing", "H"),
])
def test_object_threats_are_found(lexicon, text, entry, level):
    levels = {m["entry"]: m["level"] for m in lexicon.score(text)["matches"]}
    assert levels.get(entry) == level, levels


def test_every_entry_has_known_contexts(rows):
    from modules.audio.lexicon_store import CONTEXTS

    for r in rows:
        contexts = r["contexts"].split(", ")
        assert contexts and set(contexts) <= set(CONTEXTS), r
    by_context = {c: sum(c in r["contexts"].split(", ") for r in rows) for c in CONTEXTS}
    assert min(by_context.values()) >= 400, by_context


@pytest.mark.parametrize("text", ["Контрольна в четвер", "Поліція приїхала на виклик", "Пожежник повернувся з виїзду",
                                  "Візьміть кров на аналіз", "Заява про крадіжку велосипеда", "Ой, я забула ключі",
                                  "Палети перевезти на рампу", "the police arrived", "blood test at nine"])
def test_routine_talk_is_not_a_threat(lexicon, text):
    """every entry is a threat to life or health: professions, routine work, theft without violence are not"""
    assert lexicon.score(text)["matches"] == [], lexicon.score(text)["matches"]


def test_lexicon_has_no_property_or_routine_categories(rows):
    assert not {r["category"] for r in rows} & {"medical_minor", "drugs", "custody_escape", "fear"}
    lemmas = {(r["lemma"], r["lang"]) for r in rows if r["shout"] == "0"}          # shout-only words: below
    for lemma in ("крадіжка", "злодій", "булінг", "поліція", "кров", "ой", "стоп", "шантаж"):
        assert (lemma, "uk") not in lemmas, lemma
    for lemma in ("theft", "steal", "police", "blood", "bullying"):
        assert (lemma, "en") not in lemmas, lemma


def test_fuzzy_never_turns_a_real_word_into_a_danger_word():
    fuzzy = Lexicon.load(db=None, seed=SEED, fuzzy=True)
    assert [m["entry"] for m in fuzzy.score("горить у палаті")["matches"]] == ["горіти", "горіти у палата"]
    assert fuzzy.score("допаможіть")["matches"][0]["entry"] == "допомогти"


def test_every_word_is_checked_whatever_the_object_of_the_location():
    """the object split (contexts) is only a label: a hospital threat is found at a school and vice versa"""
    import yaml

    from core.events import make_event
    from modules.hfs.v2.acoustic import AcousticSubsystem

    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["lexicon"] = {**cfg["lexicon"], "db": None, "seed": SEED}
    a = AcousticSubsystem.from_files(os.path.join(REPO, "config", "fuzzy", "v2"), cfg)
    texts = {"school": "Код синій", "hospital": "Школу замінували", "home": "Навантажувач наїхав на людину",
             "street": "Мейдей, пожежник у пастці", "warehouse": "Чоловік мене б'є"}
    for location, text in texts.items():
        a.observe(make_event("audio", "speech", {"text": text}, location_id=location, device_id="m"), 0)
        assert a.evaluate(location, 1)["inputs"]["t_threat"] > 0, (location, text)


# --- shout-only words (TOD-63): a threat only when shouted ----------------------------------------------------------

@pytest.mark.parametrize("text, lemma", [("Поліція!", "поліція"), ("Ніж!", "ніж"), ("Кров!", "кров"),
                                         ("Швидку!", "швидка"), ("Лікаря!", "лікар"), ("Police!", "police"),
                                         ("Кисню!", "кисень")])
def test_shout_words_count_only_when_shouted(lexicon, text, lemma):
    assert lexicon.score(text)["matches"] == []                         # loudness unknown
    assert lexicon.score(text, 10)["matches"] == []                     # an ordinary voice
    shouted = lexicon.score(text, 30)
    assert shouted["shouted"] and shouted["t_basic"] == 1.0 and shouted["matches"][0]["entry"] == lemma
    assert shouted["matches"][0]["kind"] == "shout"


def test_shout_words_come_from_the_phrases_and_are_reviewed(rows):
    shouts = [r for r in rows if r["shout"] == "1"]
    assert {r["lang"] for r in shouts} == {"uk", "en"} and all(r["is_phrase"] == "0" for r in shouts)
    phrase_words = {(w, r["lang"]) for r in rows if r["is_phrase"] == "1" for w in r["lemma"].split()}
    assert sum((r["lemma"], r["lang"]) in phrase_words for r in shouts) >= len(shouts) - 3


def test_calm_talk_with_a_shout_word_is_not_a_threat(lexicon):
    assert lexicon.score("Поліція приїхала на виклик", 8)["matches"] == []
    assert lexicon.score("Візьміть кров на аналіз", 5)["matches"] == []
    assert lexicon.score("Пожежа!", 5)["t_basic"] == 1.0                 # ordinary danger words need no shout


def test_acoustic_subsystem_takes_the_loudness_of_the_fragment():
    import yaml

    from core.events import make_event
    from modules.hfs.v2.acoustic import AcousticSubsystem

    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["lexicon"] = {**cfg["lexicon"], "db": None, "seed": SEED}
    a = AcousticSubsystem.from_files(os.path.join(REPO, "config", "fuzzy", "v2"), cfg)
    for location, loudness in (("a", 32.0), ("b", 6.0)):
        a.observe(make_event("audio", "speech", {"text": "Поліція!", "loudness_db": loudness}, location_id=location,
                             device_id="m"), 0)
    a.observe(make_event("audio", "audio_level", {"intensity_db": 30.0}, location_id="c", device_id="m"), 0)
    a.observe(make_event("audio", "speech", {"text": "Ніж!"}, location_id="c", device_id="m"), 0)   # level fallback
    shout = a.inputs.words.threat("Поліція!", loudness_db=32.0)["degree_sum"]          # t = d(поліція) / 1
    assert shout > 0 and a.evaluate("a", 1)["inputs"]["t_threat"] == pytest.approx(shout)
    assert a.evaluate("b", 1)["inputs"]["t_threat"] == 0
    assert a.evaluate("c", 1)["inputs"]["t_threat"] > 0


def test_store_adds_a_shout_word(tmp_path):
    store = LexiconStore(str(tmp_path / "x.sqlite"), SCHEMA, seed=SEED)
    entry = store.add("сокира", "uk", "weapon", source="test", by="a", shout=True)
    assert entry["shout"] == 1 and entry["level"] == "H"
    with pytest.raises(ValueError):
        store.add("викличте охорону", "uk", "help_call", source="test", by="a", shout=True)   # one word only
    reader = Lexicon.load(db=str(tmp_path / "x.sqlite"), seed=SEED)
    assert reader.score("Сокира!", 30)["matches"][0]["kind"] in ("word", "shout")
