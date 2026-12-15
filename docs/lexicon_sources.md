# Danger-word lexicon — sources (L1 / TOD-63)

The lexicon of dangerous words and phrases (Ukrainian + English) that gives the threat level of a speech fragment
(acoustic subsystem: V1 `keyword_danger`, V2 R3 `t = N_dangerous / N_total` or `Σ d / N_total`).

* Categories, official basis and the words: `data/lexicon/taxonomy.yaml` (hand-written, the reviewer's file).
* Built seed (committed): `data/lexicon/danger_words.csv` (one row per lemma / phrase and language) and
  `data/lexicon/danger_forms.csv` (every inflected form → lemma). `python -m tools.lexicon_build build`.
* Master copy at run time: `data/lexicon/danger_words.sqlite` (git-ignored; dashboard «Словник», versions and history;
  `python -m tools.lexicon_build load` re-seeds it). Schema: `data/lexicon/schema.sql`.
* Lookup: `modules/audio/lexicon.py`; writer: `modules/audio/lexicon_store.py`.
* Reports: `reports/lexicon/build.md` (counts, sources, homographs, duplicates), `eval.md` (precision / recall,
  sensitivity), `bench.md` (speed at 1 M entries), `candidates_{uk,en}.csv` (words of the sources not in the lexicon,
  for review).

## 1. Danger degree of a word

d = α · S + (1 − α) · I, α = 0.5 (`lexicon.alpha`).

**S — official severity of the event the word signals.** Three official four-level scales, one per emergency service,
mapped onto the risk terms L / M / H / HH = 0.25 / 0.5 / 0.75 / 1.0 (`lexicon.levels`). The official documents give
the *order* of the levels; equal spacing is our assumption (the centres of the output terms of the fuzzy hierarchy),
checked by the sensitivity run (`reports/lexicon/eval.md`: unequal spacing 0.1 / 0.4 / 0.7 / 1.0, α 0.3 / 0.7).

| Level | S | Medical (103) | Crime (КК України ст. 12) | Civil protection (ДСНС) |
| -- | -- | -- | -- | -- |
| HH | 1.00 | критичний | особливо тяжкий злочин (> 10 років або довічне) | НС з безпосередньою загрозою життю |
| H | 0.75 | екстрений | тяжкий злочин (≤ 10 років) | ознака можливої НС (дим, запах газу) |
| M | 0.50 | неекстрений | нетяжкий злочин (штраф або ≤ 5 років) | — |
| L | 0.25 | непрофільний | кримінальний проступок | — |

Rules (TOD-63; the rule of every entry is stored with it):

1. **signalled event** — the level of the event on its scale;
2. **maximum over the axes** — a beating is a проступок by the Code but an injury is an екстрений call → H;
3. **threat or sign, one level down** — the Code separates a threat (ст. 129) from an attempt / the act (ст. 15, 115),
   ДСНС separates a sign of danger from the emergency: «вб'ю» → H, «вбивають» → HH; «дим» → H, «пожежа» → HH;
4. **call for help without a type** («допоможіть», «рятуйте», "help") → H, the level at which every service comes;
5. **no event type** — only the words of flight from a danger («тікайте», «ховайтеся», «всі на вихід») → L, never 0;
6. **ambiguous word** («ніж») — the literal meaning in an emergency, then rule 3.

**I — emotion intensity**: NRC Emotion Intensity Lexicon score of the word (English) or of its checked English gloss
(Ukrainian; the gloss is written next to the word in the taxonomy), *fear* by default, *anger* for the threat
categories (`murder_threat`, `threat`, `violence`); else the NRC Ukrainian translation column; else the mean I of the
word's category (`i_source` says which).

**Why legal penalties are a harm scale.** Sherman, Neyroud & Neyroud (2016) weight each offence by the days of
imprisonment in the official sentencing guidelines (Cambridge Crime Harm Index), because the penalty set by a
legislature is a public, reliable measure of harm; the same idea is used for Denmark and Sweden (Kärrholm, Neyroud &
Smaaland 2020, statutory minimum / maximum penalties) and Western Australia (House & Neyroud 2018). The Ukrainian
Criminal Code art. 12 already groups offences into four classes by the maximum penalty.

## 2. Official documents

| Document | What it gives | Status |
| -- | -- | -- |
| Кримінальний кодекс України, ст. 12 (класифікація кримінальних правопорушень; редакція зі змінами 2018 р., чинна з 2020 р.) | the four crime classes by maximum penalty | checked (text of art. 12) |
| КК України ст. 15, 115, 121, 122, 125, 126, 129, 146, 147, 152, 162, 185 (ч. 3), 186 (ч. 2), 187, 194 (ч. 2), 258, 263 | class of the signalled offence per category (`official_code`) | from the Code as known on 2026-12-08; **to verify against zakon.rada.gov.ua** — the site refused automated access; entries carry the note |
| Постанова КМУ № 1271 від 21.11.2012 (нормативи прибуття бригад ЕМД) and the 103 call categories (критичний / екстрений / неекстрений / непрофільний) of the МОЗ order on emergency medical care | medical levels | as in TOD-63; to verify the current edition |
| ДК 019:2010 Класифікатор надзвичайних ситуацій (codes 10200, 10300, 10840, 20720, 30100; military emergencies) | civil-protection events | codes as in TOD-63; codes marked «уточнити» in the taxonomy to be checked |
| Наказ МВС № 658 від 06.08.2018 (класифікаційні ознаки НС) | emergency vs sign of an emergency | as in TOD-63 |

## 3. Lexical sources

| Source | Language | Licence | What was taken | How |
| -- | -- | -- | -- | -- |
| Mohammad S. M. *Word Affect Intensities*. LREC 2018. NRC Emotion Intensity Lexicon v1 (+ automatic translations, incl. Ukrainian) | EN (+ UK translations) | NRC terms of use: free for non-commercial research and education, cite the paper; no redistribution | I (fear / anger) of every entry; source flag «NRC-EIL» / «NRC-EIL uk»; candidate list (fear or anger ≥ 0.7) | raw files only in git-ignored `data/lexicon/raw/`; the repository keeps the single I value of each of our entries |
| Mohammad S. M., Turney P. D. *Crowdsourcing a Word–Emotion Association Lexicon*. Computational Intelligence 29(3), 2013. NRC EmoLex v0.92 (+ Ukrainian translation) | EN + UK | as NRC above | binary fear / anger flag → source flag «EmoLex» / «EmoLex uk» | automatic translations: the Ukrainian entries are our own words, the flag only says EmoLex agrees |
| Olteanu A., Castillo C., Diaz F., Vieweg S. *CrisisLex: A Lexicon for Collecting and Filtering Microblogged Communications in Crises*. ICWSM 2014. CrisisLexRec v1.0 | EN | research data, cite the paper | crisis terms (explosion, injured, victims, …) → source flag «CrisisLex» | words and two-word terms matched against our English lemmas / glosses |
| van der Vegt I., Mozes M., Kleinberg B., Gill P. *The Grievance Dictionary: Understanding threatening language use*. Behavior Research Methods 53, 2021 (dictionary_7plus) | EN | MIT | categories threat, violence, weaponry, murder, help, suicide → source flag «Grievance (…)» | the dictionary's stems matched as prefixes (≥ 4 letters, ≤ 3 letters left) |
| Bassignana E., Basile V., Patti V. *Hurtlex: A Multilingual Lexicon of Words to Hurt*. CLiC-it 2018 (v1.2, UK and EN) | UK, EN | CC BY-SA 4.0 | **nothing as danger words**: HurtLex has no violence category usable here (slurs, insults); used only to flag entries that are also offensive words (`reports/lexicon/build.md`) | — |
| Darchuk N. P., Zuban O., Robeiko V. et al. (KNU, TextAttributor): «Словник емотивогенів», «Словник мови ворожнечі» | UK | not published as data | not used: the lists are not available for download — to request from the authors (n.darchuk@knu.ua) | — |
| Own words (this work) | UK, EN | — | every word of the taxonomy is written by us under its category; the published lexicons confirm it (source flags) or not («expert (this work)») | Ukrainian words carry an English gloss («via gloss» flags) |

Obscene and toxic word lists (e.g. TextDetox) are **not** used: swearing is not a threat. The evaluation checks that
the lexicon rarely flags toxic texts.

## 4. Evaluation data (never a source of words)

| Set | Language | Licence | Use |
| -- | -- | -- | -- |
| Own household sentences, `data/lexicon/eval_own.csv` (100 UK + 50 EN, half emergencies) | UK, EN | this work | the use case |
| Own object threats, `data/lexicon/eval_objects.csv` (10 UK per object) | UK | this work | recall per object |
| Bruni D., Bardazzi C., Tesconi M. *ThreatCore: A Benchmark for Explicit and Implicit Threat Detection*. DATA 2026 (arXiv 2605.10563) | EN | CC BY-NC-ND 4.0 | threats vs non-threats (sample of 2000) |
| Dementieva D. et al. EmoBench-UA (ukr-detect/ukr-emotions-binary, test split), 2025 | UK | CC BY 4.0 | Fear label — written fear, a loose proxy |
| Ukrainian toxicity corpus (ukr-detect/ukr-toxicity-dataset), 2024 | UK | OpenRAIL | share of toxic texts flagged (should be low) |

Downloaded by `python -m tools.lexicon_eval --fetch` into the git-ignored `data/lexicon/raw/eval/`.

## 5. Lookup

Normalise (lower case, apostrophes ' ’ ʼ and quotes unified, punctuation dropped, «!» remembered) → form → lemma from
the stored forms (pymorphy3 with the VESUM-based Ukrainian dictionary `pymorphy3-dicts-uk`, GPL; lemminflect for
English — both only when an entry is added) → hash table for words, Aho–Corasick automaton (pyahocorasick) for
phrases over the lemma sequence. Forms that are a common other word («ніж» = than, «рано» = early, «душу» = soul) are
excluded per entry (`exclude` in the taxonomy; `reports/lexicon/build.md` lists every homograph for review), so the
bare «ніж» counts only inside a phrase («у нього ніж», «кинь ніж»). Optional (off): edit distance 1 for words of 6+
letters, negation («не», "not" within 2 words → d × 0.3).

## 6. What is a danger word: a threat to life or health

Every entry signals a threat to the **life or health of people**. Not in the lexicon: theft and property damage
without violence («крадіжка», «злодій», a burst pipe), extortion and bullying, drugs (an overdose is — as a medical
state), escapes from custody, pain without danger (nausea, a bruise), interjections («ой», «стоп»), and the everyday
words of a profession — «поліція», «пожежник», «лікар», «кров», «травма» — which are said all day at a police station,
a fire station or a hospital. Phrases make such a word a threat: «пожежник у пастці», «тече кров з голови»,
«викличте поліцію». Rule 5 keeps only the words of flight from a danger («тікайте», «ховайтеся», «всі на вихід»).

## 7. Shout-only words: a threat when shouted

Some words are no threat in ordinary speech but are one when somebody shouts them alone: «Поліція!», «Ніж!»,
«Кров!», «Швидку!», «Лікаря!», «Кисню!», "Police!". They are taken from the phrases of the lexicon
(`python -m tools.lexicon_build shout-candidates` → `reports/lexicon/shout_candidates.csv`: every content word of a
phrase that is no entry itself, with the phrases it comes from; the reviewer marks the ones that are a threat when
shouted — `uk_shout` / `en_shout` in the taxonomy, column `shout`). Such a word counts only when the fragment is a
shout: at least `lexicon.shout_db` = 25 dB above the microphone's background (the start of the H loudness term of the
acoustic subsystem). The microphone controller measures every speech fragment (90th percentile of its 30 ms frame
levels, dB above the background) and sends it as `loudness_db` with the text; without it the V2 acoustic subsystem
takes the microphone's current `audio_level`. A shouted sentence counts the word too («краще ніж учора», shouted).

## 8. Objects: warehouse, school, hospital, police, fire station, street, home

Every category lists the objects whose threats it covers (`contexts` in the taxonomy, column `contexts`; dashboard
filter «об'єкти»); a word counts at every object. Object categories: `road_accident` (street; КК ст. 286 + 103
екстрений → H), `workplace_accident` (warehouse, fire station; 103 екстрений → H: forklift, crushed by a load, fall
from height), `life_support` (hospital; 103 критичний → HH: code blue, oxygen ran out, ventilator failure),
`firefighter_distress` (fire station; HH: mayday, out of air, trapped by fire), `attack_on_staff` (hospital, police,
school; КК ст. 345 + 103 екстрений → H), `missing_person` (school, hospital, street, home; rule 4 → H),
`domestic_violence` (home; КК ст. 126-1 + 103 екстрений → H), `animal_attack` (street, home, school → H),
`public_hazard` (open manhole, downed power line: sign → H); plus object phrases in the general categories (school bomb
threats, shooter in the school, ammonia leak, rack collapse, the iron is on fire, a gun taken from the officer on
duty). `reports/lexicon/eval.md` checks 10 life threats per object (`data/lexicon/eval_objects.csv`, written together
with the categories — a smoke test) and that routine talk is not flagged (`tests/test_lexicon.py`).

## 9. Open points

* Every entry is a **draft** (`reviewed_by: draft (not reviewed)`): the categories, levels and words need a review by
  a philologist / a domain expert; the dashboard records who changed what.
* Article sanctions, ДК 019:2010 codes and the МОЗ / КМУ documents: verify against the official texts.
* The KNU dictionaries would add the philologists' Ukrainian vocabulary — request them.
* Implicit threats ("you know where I live") are beyond any word list (ThreatCore recall).
