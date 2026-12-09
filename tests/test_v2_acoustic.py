"""V2-4 (TOD-60): simplified acoustic subsystem R3 — loudness above the background × threat level of the words."""
import os

import pytest

from core.events import make_event
from core.fuzzy.table import TableFIS
from core.mode import apply_mode
from modules.audio.keywords import DangerWords
from modules.hfs.v2.acoustic import AcousticInputs, AcousticSubsystem

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
LEXICON = {"db": None, "seed": os.path.join(REPO, "data", "lexicon")}      # the committed seed
CALM = "Ми вчора в офісі довго обговорювали, що на складі колись давно була пожежа, але зараз усе гаразд"


def ev(type_, payload, location="lab", device="mic-1"):
    return make_event("audio", type_, payload, location_id=location, device_id=device)


def acoustic(**kwargs):
    return AcousticSubsystem.from_files(V2, LEXICON, **kwargs)


def heard(text, loudness_db, **kwargs):
    a = acoustic(**kwargs)
    a.observe(ev("audio_level", {"intensity_db": loudness_db, "background_db": -55.0}), 0)
    a.observe(ev("speech", {"text": text}), 0)
    return a.evaluate("lab", 1)


def test_two_inputs_nine_rules_from_config():
    fis = TableFIS.load(os.path.join(V2, "acoustic.yaml"))
    assert set(fis.inputs) == {"threat", "loudness"} and len(fis.rules()) == 9
    assert fis.output_name == "r3"
    from tools.print_rules import render
    assert "9 rules:" in render(fis)


def test_threat_level_of_a_fragment():
    words = DangerWords.load(LEXICON)
    fire = 0.818                                                                   # d(пожежа), danger_words.csv
    assert words.threat("Пожежа!")["threat"] == pytest.approx(fire, abs=1e-3)     # alone: t = d(пожежа)
    calm = words.threat(CALM)                                                      # one danger word in 17
    assert calm["words"] == 17 and calm["dangerous"] == 1
    assert calm["threat"] == pytest.approx(fire / 17, abs=1e-3)
    three_of_nine = words.threat("Я кажу тобі що тут ніж і зброя є", "count")  # «тут ніж» (phrase) + зброя
    assert three_of_nine["dangerous"] == 3 and three_of_nine["threat"] == pytest.approx(3 / 9, abs=1e-3)
    assert words.threat("")["threat"] == 0
    # weighted: Σ degree / N — «тікайте» (level L) weighs less than «вибух» (level HH), d = (S + I) / 2
    run, blast = words.threat("тікайте", "weighted")["threat"], words.threat("вибух", "weighted")["threat"]
    assert run < 0.5 < blast and blast == pytest.approx((1.0 + 0.879) / 2, abs=1e-3)     # NRC fear «explosion»
    assert words.threat("тікайте", "count")["threat"] == 1.0 and words.threat("Пожежа!", "count")["threat"] == 1.0
    assert words.threat("викличте поліцію")["dangerous"] == 2                 # a phrase marks each of its tokens
    with pytest.raises(ValueError):
        words.threat("x", "max")


def test_spec_cases():
    assert heard("Добрий день, як у вас справи сьогодні", 4)["r3"]["term"] == "L"   # quiet conversation
    assert heard("Пожежа!", 30)["r3"]["term"] == "HH"                               # loud «Пожежа!»
    assert heard(CALM, 4)["r3"]["term"] in ("L", "M")                               # one word in a calm sentence
    assert heard(CALM, 4)["r3"]["term"] == "L"
    assert heard("Пожежа!", 4)["r3"]["term"] == "H"                                  # said quietly
    weighted = heard("тікайте", 30)                                                   # the default: Σ d / N
    assert weighted["inputs"]["t_threat"] < 0.5 and weighted["r3"]["term"] in ("M", "H")
    assert heard("тікайте", 30, threat_mode="count")["inputs"]["t_threat"] == 1.0


def test_loudness_relative_to_the_background_and_missing_microphone():
    a = acoustic()
    assert a.evaluate("lab", 0)["r3"] is None                                   # no microphone
    assert a.evaluate("lab", 0, available=True)["r3"]["term"] == "L"            # online, silent
    a.observe(ev("audio_level", {"intensity_db": 28.0, "background_db": -40.0}), 0)
    a.observe(ev("audio_level", {"intensity_db": 3.0, "background_db": -60.0}, device="mic-2"), 0)
    assert a.evaluate("lab", 1)["inputs"]["l_loudness"] == 28.0                 # the loudest microphone
    assert a.evaluate("lab", 20)["inputs"]["l_loudness"] == 0                   # level events stale, no sound
    a.observe(ev("sound", {"relative_db": 12.0}), 20)
    assert a.evaluate("lab", 21)["inputs"]["l_loudness"] == 12.0                # fallback: sound events
    assert a.evaluate("lab", 100)["r3"] is None                                 # everything stale


def test_riskiest_fragment_of_the_window():
    a = acoustic()
    a.observe(ev("speech", {"text": "Пожежа!"}), 0)
    a.observe(ev("speech", {"text": "Добрий день"}), 5)
    assert a.evaluate("lab", 6)["inputs"]["t_threat"] == pytest.approx(0.818, abs=1e-3)   # d(пожежа)
    assert a.evaluate("lab", 6)["inputs"]["fragment"]["text"] == "Пожежа!"
    assert a.evaluate("lab", 34)["inputs"]["t_threat"] == 0                      # 30 s window passed


def test_v1_inputs_are_not_used():
    a = acoustic()
    a.observe(ev("sound_type", {"type": "glass_break", "danger": 1.0}), 0)
    a.observe(ev("speech", {"text": "Добрий день", "speaker_status": "unknown"}), 0)
    assert not a.inputs.wants(ev("sound_type", {"type": "glass_break"}))
    assert a.evaluate("lab", 1, available=True)["r3"]["term"] == "L"
    with pytest.raises(ValueError):
        AcousticInputs(DangerWords.load(LEXICON), "loudest")


def test_v2_autonomous_mode_switches_off_classifier_and_speaker_id():
    base = {"mode": "autonomous", "audio": {"mic": {"speaker_id": True, "sound_type_classifier": True}}}
    v1 = apply_mode({**base, "hfs": {"version": "v1"}})
    assert v1["audio"]["mic"]["speaker_id"] and v1["audio"]["mic"]["sound_type_classifier"]
    v2 = apply_mode({**base, "hfs": {"version": "v2"}})
    assert not v2["audio"]["mic"]["speaker_id"] and not v2["audio"]["mic"]["sound_type_classifier"]
    multi = apply_mode({**base, "mode": "multiagent", "hfs": {"version": "v2"}})
    assert multi["audio"]["mic"]["speaker_id"]                                   # kept for Article 2


def test_surface(tmp_path):
    from tools.plot_surfaces_v2 import main

    assert main(["--out", str(tmp_path), "--points", "11"]) == 0
    assert (tmp_path / "acoustic.png").is_file()


def test_mic_controller_skips_the_classifier_when_off():
    from types import SimpleNamespace

    from modules.audio.mic_controller import MicController

    calls = []
    fake = SimpleNamespace(cfg={"sound_type_classifier": False}, sound_executor=None,
                           _classify_sound=lambda *a: calls.append(a))
    MicController._submit_sound(fake, None, "background", 3.0)
    assert calls == []
    fake.cfg["sound_type_classifier"] = True
    MicController._submit_sound(fake, None, "background", 3.0)
    assert len(calls) == 1
