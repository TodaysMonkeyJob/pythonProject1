"""
Sensor emulators of the campaign: real driver / worker code fed with recorded raw data instead of hardware.

``GrapheneEmulator`` = the gas worker (``modules/gas/worker.GasWorker.poll_once``: graphene curve → ``GasPredictor``
classifier + regressor → ``gas_reading`` with the model-range floor, alerts, ``GasHealth`` self-diagnostics →
``device_health``) reading resistance curves of ``data/gas/data.xls`` (16 gate voltages) with added noise. The events
it publishes are collected instead of going to the bus.
"""
import functools
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from core.events import Event
from tests.campaign.common import REPO


@functools.lru_cache(maxsize=1)
def graphene_dataset():
    from modules.gas.data import CLASS_NAMES, load_dataset

    data = load_dataset(os.path.join(REPO, "data", "gas", "data.xls"))
    return data, CLASS_NAMES


def graphene_rows() -> List[Dict[str, Any]]:
    """:return: [{row, gas, vol_pct}] of the data set (gas = class name; clean air: vol_pct 0)"""
    data, names = graphene_dataset()
    return [{"row": i, "gas": names[int(g)], "vol_pct": float(c)} for i, (g, c) in enumerate(zip(data.y_gas,
                                                                                                 data.y_conc,
                                                                                                 strict=True))]


@functools.lru_cache(maxsize=1)
def _config() -> Dict[str, Any]:
    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gas = {**cfg["gas"], "mode": "replay"}
    for key in ("classifier_path", "regressor_path", "data_path", "gases"):
        if gas.get(key) and not os.path.isabs(gas[key]):
            gas[key] = os.path.join(REPO, gas[key])
    trust = {**(cfg.get("trust") or {}), "health": True}
    if trust.get("registry_config") and not os.path.isabs(trust["registry_config"]):
        trust["registry_config"] = os.path.join(REPO, trust["registry_config"])
    return {"gas": gas, "trust": trust}


@functools.lru_cache(maxsize=1)
def _predictor():
    from modules.gas.inference import GasPredictor

    cfg = _config()["gas"]
    return GasPredictor(cfg["classifier_path"], cfg["regressor_path"])


class GrapheneEmulator:
    def __init__(self, location: str, device: str):
        from modules.gas.worker import GasWorker

        self.events: List[Tuple[float, Event]] = []
        self.now = 0.0
        self.curve: Optional[List[float]] = None
        config = {**_config(), "_device": {"device_id": device, "location_id": location}}
        emulator = self

        class Worker(GasWorker):
            def publish(self, event: Event) -> None:          # collected, not sent to a bus
                emulator.events.append((emulator.now, event))

        self.worker = Worker(None, None, config, predictor=_predictor(), reader=self._read,
                             clock=lambda: self.now)
        self.worker.setup()

    def _read(self) -> List[float]:
        if self.curve is None:
            raise OSError("no data from the sensor")          # cable out: the reader fails
        return self.curve

    def poll(self, t: float, curve: Optional[List[float]]) -> None:
        self.now, self.curve = t, curve
        self.worker.poll_once()


def noisy_curve(row: int, rng: np.random.Generator, noise: float) -> List[float]:
    data, _ = graphene_dataset()
    x = np.asarray(data.X[int(row)], float)
    return list(x * (1 + rng.normal(0, noise, size=x.shape)))
