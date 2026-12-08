# Danger-word lexicon — evaluation

`python -m tools.lexicon_eval` — prediction: the fragment contains at least one danger word or phrase of the lexicon. Large sets are sampled (2000, seed 42).

| set | lang | n | positives | precision | recall | F1 | flagged negatives | AUC of t_weighted |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| own uk | uk | 100 | 50 | 0.942 | 0.98 | 0.961 | 0.06 | 0.978 |
| own en | en | 50 | 25 | 0.828 | 0.96 | 0.889 | 0.2 | 0.952 |
| ThreatCore (explicit + implicit) | en | 2000 | 1134 | 0.763 | 0.429 | 0.549 | 0.174 | 0.632 |
| ThreatCore (explicit only) | en | 1577 | 711 | 0.722 | 0.553 | 0.626 | 0.174 | 0.702 |
| EmoBench-UA test (Fear) | uk | 2234 | 151 | 0.148 | 0.126 | 0.136 | 0.052 | 0.537 |
| Ukrainian toxicity (toxic) | uk | 2000 | 1030 | 0.587 | 0.052 | 0.096 | 0.039 | 0.507 |

How to read: *own* sentences are household emergencies vs calm speech — the use case. ThreatCore threats are written social-media threats, many implicit («you know where I live»), which no word list finds. EmoBench-UA Fear is written fear (anxiety, news), not an emergency, so its recall is a loose proxy. On the toxicity corpus the lexicon should flag few texts: insults are not danger.

## Sensitivity (TOD-63): α and the level spacing

The binary decision does not depend on α or the level numbers; the weighted threat does. AUC of t_weighted per set, and the share of own sentences whose acoustic R3 level (at 15 dB above the background) differs from the default.

| variant | own uk | own en | ThreatCore (explicit + implicit) | ThreatCore (explicit only) | EmoBench-UA test (Fear) | Ukrainian toxicity (toxic) | R3 level changed (own) |
| -- | -- | -- | -- | -- | -- | -- | -- |
| default (α 0.5, equal levels) | 0.978 (F1 0.961) | 0.952 (F1 0.889) | 0.632 (F1 0.549) | 0.702 (F1 0.626) | 0.537 (F1 0.136) | 0.507 (F1 0.096) | 0.0 |
| α 0.3 | 0.978 (F1 0.961) | 0.95 (F1 0.889) | 0.632 (F1 0.549) | 0.702 (F1 0.626) | 0.537 (F1 0.136) | 0.507 (F1 0.096) | 0.027 |
| α 0.7 | 0.978 (F1 0.961) | 0.955 (F1 0.889) | 0.632 (F1 0.549) | 0.702 (F1 0.626) | 0.537 (F1 0.136) | 0.507 (F1 0.096) | 0.06 |
| unequal levels 0.1 / 0.4 / 0.7 / 1.0 | 0.977 (F1 0.961) | 0.952 (F1 0.889) | 0.632 (F1 0.549) | 0.702 (F1 0.626) | 0.537 (F1 0.136) | 0.507 (F1 0.096) | 0.04 |
| negation on (× 0.3) | 0.978 (F1 0.961) | 0.952 (F1 0.889) | 0.632 (F1 0.549) | 0.702 (F1 0.626) | 0.537 (F1 0.136) | 0.506 (F1 0.096) | 0.013 |
| fuzzy on (edit distance 1) | 0.963 (F1 0.933) | 0.955 (F1 0.857) | 0.65 (F1 0.647) | 0.684 (F1 0.623) | 0.536 (F1 0.133) | 0.5 (F1 0.159) | 0.04 |

## Objects: life threats typical of each object

`data/lexicon/eval_objects.csv`: 10 Ukrainian sentences per object, every one a threat to life or health. Written together with the object categories of the lexicon — a smoke test, not an unbiased estimate; precision is measured on the own sentences above (half of them calm).

| object | threats | found | recall | missed |
| -- | -- | -- | -- | -- |
| warehouse | 10 | 10 | 1.0 | — |
| school | 10 | 10 | 1.0 | — |
| hospital | 10 | 10 | 1.0 | — |
| police | 10 | 10 | 1.0 | — |
| fire_station | 10 | 10 | 1.0 | — |
| street | 10 | 10 | 1.0 | — |
| home | 10 | 10 | 1.0 | — |
| all | 70 | 70 | 1.0 | — |

## Examples (default lexicon, own sentences only — the public sets are reported as counts)

**own uk** — missed: «Прорвало трубу, вода заливає щиток»

false alarms: «Цей фільм просто вогонь» (вогонь); «Футбольний матч був вибуховий» (вибуховий); «Колись давно тут була пожежа, а тепер парк» (пожежа)

**own en** — missed: «The pipe burst and water is everywhere»

false alarms: «This song is fire» (fire); «The show bombed at the box office» (bomb); «She shot a great photo» (shoot); «That joke killed me» (kill); «I'm dying to see the new film» (die)
