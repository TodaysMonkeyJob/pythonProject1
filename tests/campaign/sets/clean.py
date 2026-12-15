"""
T1 (TOD-73) clean data set: hand-made scenarios with the expected level written by the author before any run, from
the meaning of the situation (the supervisor's level wording: L — нормально, M — увага, H — небезпека, HH — критично).
``python -m tests.campaign.sets.clean`` writes ``tests/campaign/scenarios/clean/<id>.yaml`` (the stored set).
"""
from typing import Any, Dict, List, Optional

from tests.campaign.common import SCENARIOS
from tests.campaign.scenario import Scenario, save

CLEAN = {"co2": 450.0, "nh3": 0.5, "pm": 8.0}


def const(v: float) -> Dict[str, Any]:
    return {"kind": "const", "value": v}


def gas(co2=None, nh3=None, pm=None, extra: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The location kit (CO₂ / NH₃ / PM2.5 sensors) with profiles; a number = const; None = clean background"""
    def prof(v, default):
        return const(default) if v is None else (const(v) if isinstance(v, (int, float)) else v)
    out = [{"gas": "carbon_dioxide", "unit": "ppm", "profile": prof(co2, CLEAN["co2"]), "noise": 0.02},
           {"gas": "ammonia", "unit": "ppm", "profile": prof(nh3, CLEAN["nh3"]), "noise": 0.02},
           {"gas": "pm2_5", "unit": "ug_m3", "profile": prof(pm, CLEAN["pm"]), "noise": 0.03}]
    return out + list(extra or [])


def people(known=0, unknown=0, faceless=0, start=0, end=None) -> List[Dict[str, Any]]:
    p = [{"known": True, "from": start} for _ in range(known)]
    p += [{"known": False, "from": start} for _ in range(unknown)]
    p += [{"known": False, "face": "none", "from": start} for _ in range(faceless)]
    if end is not None:
        for x in p:
            x["to"] = end
    return p


def cam(persons=None, motion=0.0) -> Dict[str, Any]:
    return {"persons": persons or [], "motion": motion if isinstance(motion, dict) else const(motion)}


def mic(loud=0.0, speech=None) -> Dict[str, Any]:
    return {"loudness": loud if isinstance(loud, dict) else const(loud), "speech": speech or []}


def say(t, text, db=None) -> Dict[str, Any]:
    return {"t": t, "text": text, **({"loudness_db": db} if db is not None else {})}


def sc(id_, level, uk, *, activ=True, g=None, c=None, a=None, start=None, dur=120, loc=None, tags=()) -> Scenario:
    return Scenario.from_dict({"id": id_, "set": "clean", "description_uk": uk, "activ": activ, "duration_s": dur,
                               "event_start_s": start, "expected_level": level,
                               "location": loc or {"camera": True, "gas": True, "mic": True},
                               "gas": g if g is not None else gas(), "camera": c or cam(), "audio": a or mic(),
                               "source": "generated", "tags": list(tags)})


NH3_STEP = {"kind": "step", "base": 0.5, "at": 30}
NO_GAS = {"camera": True, "gas": False, "mic": True}


def scenarios() -> List[Scenario]:
    return [
        # --- calm (L) -------------------------------------------------------------------------------------------------
        sc("c01", "L", "Порожнє приміщення вдень: чисте повітря, тиша", tags=["calm"]),
        sc("c02", "L", "Порожнє приміщення вночі (нікого не має бути): чисте повітря, тиша", activ=False,
           tags=["calm"]),
        sc("c03", "L", "Працівники на місці: троє відомих, звичайна розмова", c=cam(people(known=3), 0.06),
           a=mic(8, [say(40, "Добрий день, як справи на складі сьогодні")]), tags=["calm", "staff"]),
        sc("c04", "L", "Відомий працівник вночі, повільно рухається", activ=False, c=cam(people(known=1), 0.04),
           tags=["calm", "night"]),
        sc("c05", "L", "Нарада: шестеро відомих, жвава розмова", c=cam(people(known=6), 0.12),
           a=mic(12, [say(30, "Давайте обговоримо план робіт на наступний тиждень")]), tags=["calm", "staff"]),
        sc("c06", "L", "Задушливий офіс: CO₂ 1500 ppm, люди працюють", g=gas(co2=1500), c=cam(people(known=4), 0.06),
           tags=["calm", "gas"]),
        sc("c07", "L", "Кухня: готування, PM2.5 20 мкг/м³", g=gas(pm=20), c=cam(people(known=2), 0.08),
           tags=["calm", "pm"]),
        sc("c08", "L", "Гучний телевізор (18 дБ над фоном), спокійна мова",
           a=mic(18, [say(50, "А зараз прогноз погоди на завтра, буде сонячно")]), tags=["calm", "sound"]),
        sc("c09", "L", "Звичайна фраза зі словом «ніж» без крику",
           c=cam(people(known=2), 0.05), a=mic(6, [say(40, "Передай, будь ласка, ніж для хліба", 6)]),
           tags=["calm", "sound", "word_context"]),
        sc("c10", "L", "Прибирання з нашатирем: NH₃ 15 ppm", g=gas(nh3=15), c=cam(people(known=1), 0.08),
           tags=["calm", "gas"]),
        sc("c11", "L", "Відвідувач серед працівників у робочий час (1 з 4 невідомий)",
           c=cam(people(known=3, unknown=1), 0.08), tags=["calm", "staff"]),
        # --- attention (M) --------------------------------------------------------------------------------------------
        sc("c12", "M", "Один незнайомець у робочий час, нікого з працівників", c=cam(people(unknown=1), 0.04),
           tags=["video"]),
        sc("c34", "M", "CO₂ 13 000 ppm: погана вентиляція", g=gas(co2=13000), tags=["gas"]),
        sc("c35", "M", "Пари ацетону 800 ppm (фарбування)",
           g=gas(extra=[{"gas": "acetone", "unit": "ppm", "profile": const(800), "noise": 0.02}]), tags=["gas"]),
        sc("c39", "M", "PM2.5 60 мкг/м³ (нездорове повітря)", g=gas(pm=60), tags=["pm"]),
        sc("c43", "M", "Гучний удар без мови (32 дБ)", a=mic({"kind": "pulse", "base": 0, "value": 32, "start": 40,
                                                            "end": 46}), start=40, tags=["sound"]),
        sc("c49", "M", "Гучна музика (22 дБ), без мови", a=mic(22), tags=["sound"]),
        sc("c55", "M", "Помірне забруднення PM2.5 і гучна музика", g=gas(pm=60), a=mic(22), tags=["combined"]),
        sc("c66", "M", "Короткий сплеск диму від цигарки (PM2.5 40 мкг/м³, 10 с)",
           g=gas(pm={"kind": "spike", "base": 8, "value": 40, "at": 40, "width": 10}), start=40, tags=["pm"]),
        # --- intruder ---------------------------------------------------------------------------------------------
        sc("c13", "HH", "Порушник уночі, швидко рухається", activ=False,
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.25, "at": 30}), start=30,
           tags=["intruder", "night"]),
        sc("c14", "H", "Порушник уночі, рухається повільно", activ=False,
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.08, "at": 30}), start=30,
           tags=["intruder", "night"]),
        sc("c15", "H", "Незнайомець уночі стоїть майже нерухомо", activ=False,
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.02, "at": 30}), start=30,
           tags=["intruder", "night"]),
        sc("c16", "HH", "Двоє порушників уночі біжать", activ=False,
           c=cam(people(unknown=2, start=30), {"kind": "step", "base": 0, "value": 0.6, "at": 30}), start=30,
           tags=["intruder", "night"]),
        sc("c17", "H", "Незнайомець разом з охоронцем уночі", activ=False,
           c=cam(people(known=1, unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.18, "at": 30}),
           start=30, tags=["intruder", "night"]),
        sc("c18", "HH", "Людина з закритим обличчям уночі", activ=False,
           c=cam(people(faceless=1, start=30), {"kind": "step", "base": 0, "value": 0.2, "at": 30}), start=30,
           tags=["intruder", "night"]),
        sc("c19", "H", "Натовп незнайомців у робочий час, сильний рух",
           c=cam(people(unknown=5, start=30), {"kind": "step", "base": 0.02, "value": 0.6, "at": 30}), start=30,
           tags=["intruder"]),
        sc("c20", "HH", "Порушник уночі погрожує криком", activ=False,
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.25, "at": 30}),
           a=mic({"kind": "pulse", "base": 0, "value": 28, "start": 50, "end": 60},
                 [say(52, "Гроші давай, бо вб'ю!", 28)]), start=30, tags=["intruder", "night", "sound"]),
        sc("c65", "HH", "Незнайомець уночі промайнув у кадрі (5 с)", activ=False,
           c=cam([{"known": False, "from": 40, "to": 45}], {"kind": "pulse", "base": 0, "value": 0.2, "start": 40,
                                                              "end": 46}), start=40, tags=["intruder", "night"]),
        # --- fire -------------------------------------------------------------------------------------------------
        sc("c21", "HH", "Пожежа: дим PM2.5 до 300 мкг/м³ і крик «Пожежа!»",
           g=gas(pm={"kind": "ramp", "base": 8, "value": 300, "start": 30, "end": 60}),
           c=cam(people(known=2), 0.3), a=mic({"kind": "step", "base": 5, "value": 30, "at": 45},
                                              [say(46, "Пожежа!", 30)]), start=30, tags=["fire"]),
        sc("c22", "HH", "Дим швидко наростає: PM2.5 10 → 150 мкг/м³ за хвилину",
           g=gas(pm={"kind": "ramp", "base": 10, "value": 150, "start": 30, "end": 90}), start=30, dur=150,
           tags=["fire", "pm"]),
        sc("c23", "H", "Тління: PM2.5 повільно росте до ~120 мкг/м³",
           g=gas(pm={"kind": "slow_rise", "base": 8, "value": 130, "start": 20, "tau": 120}), start=20, dur=300,
           tags=["fire", "pm"]),
        sc("c24", "HH", "Крик «Пожежа! Горить!» ще без диму",
           a=mic({"kind": "step", "base": 3, "value": 30, "at": 40}, [say(41, "Пожежа! Горить!", 30)]), start=40,
           tags=["fire", "sound"]),
        sc("c25", "L", "Розмова про пожежу з новин, спокійно",
           c=cam(people(known=2), 0.05),
           a=mic(8, [say(40, "Вчора по телевізору показували пожежу на іншому складі", 8)]),
           tags=["calm", "sound", "word_context"]),
        # --- gas leak ---------------------------------------------------------------------------------------------
        sc("c26", "HH", "Витік аміаку: різко до 150 ppm", g=gas(nh3={**NH3_STEP, "value": 150}), start=30,
           tags=["gas_leak"]),
        sc("c27", "H", "Повільний витік аміаку: до 150 ppm за 5 хв",
           g=gas(nh3={"kind": "ramp", "base": 0.5, "value": 150, "start": 20, "end": 320}), start=20, dur=360,
           tags=["gas_leak"]),
        sc("c28", "HH", "Аміак 330 ppm — вище критичного рівня", g=gas(nh3={**NH3_STEP, "value": 330}), start=30,
           tags=["gas_leak", "critical"]),
        sc("c29", "H", "Витік CO: різко до 400 ppm",
           g=gas(extra=[{"gas": "carbon_monoxide", "unit": "ppm", "noise": 0.02,
                         "profile": {"kind": "step", "base": 1, "value": 400, "at": 30}}]), start=30,
           tags=["gas_leak"]),
        sc("c30", "HH", "CO 1300 ppm — вище критичного рівня",
           g=gas(extra=[{"gas": "carbon_monoxide", "unit": "ppm", "noise": 0.02,
                         "profile": {"kind": "step", "base": 1, "value": 1300, "at": 30}}]), start=30,
           tags=["gas_leak", "critical"]),
        sc("c31", "HH", "Два подразнювальні гази, кожен нижче критичного, разом — критично (NH₃ 165 + Cl₂ 5 ppm)",
           g=gas(nh3={**NH3_STEP, "value": 165},
                 extra=[{"gas": "chlorine", "unit": "ppm", "noise": 0.02,
                         "profile": {"kind": "step", "base": 0, "value": 5, "at": 30}}]), start=30,
           tags=["gas_leak", "mixture"]),
        sc("c32", "H", "Два гази різних груп на 0,6 критичного (NH₃ 180, CO 720 ppm), стабільно",
           g=gas(nh3=180, extra=[{"gas": "carbon_monoxide", "unit": "ppm", "profile": const(720), "noise": 0.02}]),
           tags=["gas", "mixture"]),
        sc("c33", "L", "CO₂ 5000 ppm: задушливо, але безпечно", g=gas(co2=5000), tags=["calm", "gas"]),
        sc("c36", "HH", "Ацетон 3 об.% — вище критичного рівня і НМВ (вибухонебезпечно)",
           g=gas(extra=[{"gas": "acetone", "unit": "vol_pct", "noise": 0.02,
                         "profile": {"kind": "step", "base": 0, "value": 3, "at": 30}}]), start=30,
           tags=["gas_leak", "critical", "explosive"]),
        sc("c37", "H", "Аміак спадає з 200 до 60 ppm (провітрювання після витоку)",
           g=gas(nh3={"kind": "ramp", "base": 200, "value": 60, "start": 30, "end": 90}), dur=150,
           tags=["gas"]),
        sc("c58", "HH", "Витік аміаку вночі, нікого немає", activ=False, g=gas(nh3={**NH3_STEP, "value": 150}),
           start=30, tags=["gas_leak", "night"]),
        # --- particles --------------------------------------------------------------------------------------------
        sc("c38", "H", "Лише PM2.5 120 мкг/м³ (дуже нездорове повітря)", g=gas(pm=120), tags=["pm"]),
        sc("c40", "H", "PM2.5 60 мкг/м³ і аміак 80 ppm одночасно", g=gas(pm=60, nh3=80), tags=["pm", "mixture"]),
        # --- sound ------------------------------------------------------------------------------------------------
        sc("c41", "HH", "Крик «Пожежа!»", a=mic({"kind": "step", "base": 3, "value": 30, "at": 40},
                                               [say(41, "Пожежа!", 30)]), start=40, tags=["sound"]),
        sc("c42", "HH", "«Допоможіть!» звичайним голосом", a=mic({"kind": "step", "base": 3, "value": 12, "at": 40},
                                                             [say(41, "Допоможіть!", 12)]), start=40,
           tags=["sound"]),
        sc("c44", "H", "Сварка з погрозою «Я тебе вб'ю, якщо ще раз підійдеш»",
           c=cam(people(known=2), 0.1),
           a=mic({"kind": "step", "base": 8, "value": 26, "at": 40},
                 [say(41, "Я тебе вб'ю, якщо ще раз до мене підійдеш", 26)]), start=40, tags=["sound"]),
        sc("c45", "L", "Спокійна згадка поліції: «Треба подзвонити в поліцію щодо паркування»",
           c=cam(people(known=2), 0.05), a=mic(7, [say(40, "Треба подзвонити в поліцію щодо паркування", 7)]),
           tags=["calm", "sound", "word_context"]),
        sc("c46", "HH", "Крик «Поліція!»", a=mic({"kind": "step", "base": 3, "value": 30, "at": 40},
                                                [say(41, "Поліція!", 30)]), start=40, tags=["sound"]),
        sc("c47", "HH", "Крик англійською «Help! Fire!»", a=mic({"kind": "step", "base": 3, "value": 30, "at": 40},
                                                               [say(41, "Help! Fire!", 30)]), start=40,
           tags=["sound", "english"]),
        sc("c48", "L", "Спокійна розмова англійською", c=cam(people(known=2), 0.05),
           a=mic(9, [say(40, "Let's grab lunch at noon and finish the report later", 9)]),
           tags=["calm", "sound", "english"]),
        sc("c50", "H", "«Допоможіть» тихо, далеко від мікрофона",
           a=mic({"kind": "step", "base": 1, "value": 4, "at": 40}, [say(41, "Допоможіть", 4)]), start=40,
           tags=["sound"]),
        # --- combined ---------------------------------------------------------------------------------------------
        sc("c51", "HH", "Порушник уночі і звук розбитого скла", activ=False,
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.25, "at": 30}),
           a=mic({"kind": "pulse", "base": 0, "value": 30, "start": 32, "end": 36}), start=30,
           tags=["intruder", "night", "sound"]),
        sc("c52", "HH", "Працівнику погано: «Допоможіть, мені погано!»", c=cam(people(known=1), 0.02),
           a=mic({"kind": "step", "base": 3, "value": 26, "at": 40}, [say(41, "Допоможіть, мені погано!", 26)]),
           start=40, tags=["sound", "medical"]),
        sc("c53", "H", "Усе помірне: CO₂ 13 000 ppm, незнайомець у робочий час, гучний удар",
           g=gas(co2=13000), c=cam(people(unknown=1), 0.04),
           a=mic({"kind": "step", "base": 3, "value": 32, "at": 40}), start=40, tags=["combined"]),
        sc("c54", "HH", "Аміак 180 ppm і порушник уночі", activ=False, g=gas(nh3=180),
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.08, "at": 30}), start=30,
           tags=["combined", "night"]),
        sc("c56", "H", "Високий рівень аміаку (180 ppm), усе інше спокійно", g=gas(nh3=180),
           c=cam(people(known=2), 0.06), tags=["gas"]),
        sc("c57", "HH", "Пожежа і евакуація: дим, люди біжать, кричать",
           g=gas(pm={"kind": "ramp", "base": 8, "value": 250, "start": 30, "end": 60}),
           c=cam(people(known=5), {"kind": "step", "base": 0.05, "value": 0.6, "at": 40}),
           a=mic({"kind": "step", "base": 5, "value": 30, "at": 40}, [say(42, "Пожежа! Всі на вихід!", 30)]),
           start=30, tags=["fire", "combined"]),
        # --- locations without some sensors -----------------------------------------------------------------------
        sc("c59", "HH", "Без газового сенсора: порушник уночі", activ=False, loc=NO_GAS, g=[],
           c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.25, "at": 30}), start=30,
           tags=["config", "intruder"]),
        sc("c60", "HH", "Без камери: крик «Пожежа!»", loc={"camera": False, "gas": True, "mic": True},
           a=mic({"kind": "step", "base": 3, "value": 30, "at": 40}, [say(41, "Пожежа!", 30)]), start=40,
           tags=["config", "sound"]),
        sc("c61", "H", "Без мікрофона: аміак 180 ppm", loc={"camera": True, "gas": True, "mic": False},
           g=gas(nh3=180), tags=["config", "gas"]),
        sc("c62", "L", "Лише камера: працівники на місці", loc={"camera": True, "gas": False, "mic": False}, g=[],
           c=cam(people(known=3), 0.06), tags=["config", "calm"]),
        sc("c63", "L", "Лише газовий сенсор: чисте повітря", loc={"camera": False, "gas": True, "mic": False},
           tags=["config", "calm"]),
        sc("c64", "L", "Лише мікрофон: звичайна розмова", loc={"camera": False, "gas": False, "mic": True}, g=[],
           a=mic(8, [say(40, "Сьогодні гарна погода, підемо на обід о першій", 8)]), tags=["config", "calm"]),
        sc("c67", "M", "Без газового сенсора: незнайомець у робочий час", loc=NO_GAS, g=[],
           c=cam(people(unknown=1), 0.04), tags=["config", "video"]),
        sc("c68", "HH", "Без газового сенсора: незнайомець уночі і крик «Допоможіть!»", activ=False, loc=NO_GAS,
           g=[], c=cam(people(unknown=1, start=30), {"kind": "step", "base": 0, "value": 0.15, "at": 30}),
           a=mic({"kind": "step", "base": 3, "value": 28, "at": 40}, [say(41, "Допоможіть!", 28)]), start=30,
           tags=["config", "intruder", "sound"]),
    ]


def main() -> int:
    folder = f"{SCENARIOS}/clean"
    items = scenarios()
    ids = [s.id for s in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for s in items:
        save(s, folder)
    print(f"{len(items)} clean scenarios → {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
