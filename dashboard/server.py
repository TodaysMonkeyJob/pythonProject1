"""
Real-time monitoring dashboard (F7): FastAPI + uvicorn in its own process.

* ``/`` — single page (``dashboard/static/index.html``): camera, system status, transcripts, event log, gas chart,
  GPT decisions.
* ``/ws`` — every bus event (forwarded by the orchestrator to the control queue) is pushed to the browsers; on
  connect the last ``history_events`` events from ``logs/<date>/events.jsonl`` are sent first.
* ``/video`` — MJPEG (``multipart/x-mixed-replace``) of the annotated frames in the vision shared buffer, at most
  ``dashboard_fps``; the JPEGs are already encoded by F1, so streaming costs almost no CPU.
* ``/api/status`` — module heartbeats (alive / age, FPS, mic state), CPU temperature, RAM, CPU load.
* ``/api/snapshot/{id}`` — what GPT got (``digest``) and the full snapshot JSON from the outbox.
* ``/api/incident/{id}`` — download the local incident archive (zip).
* ``/api/persons`` (F9) — the identity registry: ``GET`` list (+ ``aliases`` of merged ids), ``PATCH /{id}``
  ``{display_name}``, ``POST /{id}/merge`` ``{target_id}``, ``DELETE /{id}``, ``GET /{id}/thumbnail``. The single
  rename point: changes are published as ``identity_*`` events, so every module and browser updates at once.
  F14: ``GET /api/persons/duplicates`` (review queue), ``POST …/duplicates/scan`` (run the dedup job now),
  ``POST …/duplicates/{id}/merge`` / ``/reject`` ("not the same person" = permanent cannot-link),
  ``GET /api/identity/merges`` (history) and ``POST /api/identity/merges/{event_id}/undo``.
* ``/api/devices`` (F11) — cameras / microphones / sensors with status, location, enabled and the live state of
  their pipelines; ``PATCH /api/devices/{id}`` ``{location_id, name, enabled}``, ``POST /api/locations`` ``{name}``.
  ``/video?device=<id>`` streams one camera.
* F12 (TOD-23): ``/api/locations`` CRUD (+ ``/reorder``, ``/{id}/summary``, ``/{id}/ack``) — live summaries come as
  ``location_summary`` events and are pushed to the browsers; ``/api/notifications`` (``?unacked=true``,
  ``POST /{id}/ack``). Acknowledging publishes ``notification_acked`` (the locations module clears the alerts).

HTTP Basic auth with ``DASHBOARD_USER`` / ``DASHBOARD_PASS`` (.env). Without credentials the server only listens on
127.0.0.1. F11: a second HTTPS server (``network.node_port``, 8443, self-signed certificate from the system openssl)
serves remote nodes (``dashboard/node.py``: phone page ``/node``, Pi agents) on the LAN with pairing tokens; on that
port the dashboard itself needs the credentials. The web servers run in background threads; the module loop keeps
sending heartbeats and handles "stop", so a closed browser tab never affects other modules.
"""
import asyncio
import base64
import collections
import glob
import json
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Deque, Dict, List, Optional, Set

from core.events import Event
from core.module import BaseModule
from system_setup.logger_setup import init_logger

logger = init_logger()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
HEARTBEAT_ALIVE_SEC = 15


def cpu_temperature() -> Optional[float]:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read()) / 1000, 1)
    except (OSError, ValueError):
        return None


def reverse_lines(path: str, chunk: int = 1 << 20):
    """Lines of a file from the last one to the first, read in chunks (big event logs are not loaded whole)."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        position, rest = f.tell(), b""
        while position > 0:
            step = min(chunk, position)
            position -= step
            f.seek(position)
            lines = (f.read(step) + rest).split(b"\n")
            rest = lines[0]
            for line in reversed(lines[1:]):
                if line.strip():
                    yield line.decode("utf-8", "replace")
        if rest.strip():
            yield rest.decode("utf-8", "replace")


def query_history(log_dir: str, location_id: Optional[str] = None, types: Optional[List[str]] = None,
                  since: Optional[str] = None, limit: int = 1000, max_days: int = 2) -> List[Dict[str, Any]]:
    """
    F13 details pages: events of a location from ``logs/<day>/events.jsonl``, newest first.

    :param types: event types to keep (cheap substring pre-filter before parsing)
    :param since: ISO timestamp; older events end the scan
    """
    needles = [f'"type":"{t}"' for t in types or []]
    out: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*", "events.jsonl")), reverse=True)[:max_days]:
        for line in reverse_lines(path):
            if needles and not any(n in line for n in needles):
                continue
            if location_id and f'"location_id":"{location_id}"' not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if since and event.get("timestamp", "") < since:
                return out
            if location_id and event.get("location_id") != location_id:
                continue
            out.append(event)
            if len(out) >= limit:
                return out
    return out


def load_history(log_dir: str, limit: int) -> List[str]:
    """
    :return: The last `limit` events (JSON strings) from the newest events.jsonl files
    """
    lines: List[str] = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*", "events.jsonl")), reverse=True):
        try:
            with open(path, encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f if line.strip()] + lines
        except OSError:
            continue
        if len(lines) >= limit:
            break
    return lines[-limit:]


def parse_viewers(value: Any) -> Dict[str, str]:
    """``DASHBOARD_VIEWERS="anna:pw1,ivan:pw2"`` (or a mapping) → {name: password}"""
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    out = {}
    for item in str(value or "").split(","):
        name, _, secret = item.strip().partition(":")
        if name and secret:
            out[name] = secret
    return out


class DashboardState:
    """Thread-safe-enough shared state: written by the module thread, read by the web server thread."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.heartbeats: Dict[str, Dict[str, Any]] = {}
        self.mic_state: Optional[str] = None
        self.started = time.time()
        self.clients: Set[Any] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.recent: Deque[str] = collections.deque(maxlen=500)
        self.hfs_last: Dict[str, Dict[str, Any]] = {}        # location → the latest hfs_risk payload (TOD-70)
        self.registry = None  # core.identity.IdentityRegistry (F9), set by the module
        self.devices = None   # core.devices.DeviceRegistry (F11), set by the module
        self.locations = None      # core.locations.LocationRegistry (F12)
        self.notifications = None  # modules.notify.service.NotificationService (F12; list / acknowledge)
        self.summaries: Dict[str, Dict[str, Any]] = {}   # location_id → latest location_summary
        from core.mode import mode_of

        self.mode = {"mode": mode_of(config), "locations": dict(config.get("mode_locations") or {}),
                     "source": config.get("mode_source") or "config"}   # TOD-52: updated by mode_changed
        self.agents: Optional[Dict[str, Any]] = None     # B2: latest agent_status of the agents module
        self.calibration: Dict[str, Dict[str, Any]] = {}  # C1 (TOD-54): device_id → latest calibration_status
        self.health: Dict[str, Dict[str, Any]] = {}       # TOD-68: device_id → latest device_health
        self.agents_at = 0.0
        self.publish = None        # BaseModule.publish of the dashboard module
        from dashboard.node import NodeHub

        self.node_hub = NodeHub(self, config)

    def on_event(self, data: str) -> None:
        """Called in the module thread for every forwarded event (JSON string)."""
        try:
            event = Event.from_json(data)
        except ValueError:
            return
        if event.type == "heartbeat":
            self.heartbeats[event.payload.get("module", "?")] = {**event.payload, "at": time.time()}
            return
        if event.type == "mode_changed":      # TOD-52
            self.mode = {"mode": event.payload["mode"], "locations": event.payload.get("locations") or {},
                         "source": "dashboard"}
        if event.type == "agent_status":      # B2 (TOD-49): page «Агенти» polls /api/agents
            self.agents, self.agents_at = event.payload, time.time()
            return
        if event.type == "location_summary":  # live, every ~2 s: pushed, not kept in the event history
            self.summaries[event.payload["location_id"]] = event.payload
            if self.loop is not None and self.clients:
                asyncio.run_coroutine_threadsafe(self.broadcast(data), self.loop)
            return
        if event.type == "calibration_status":   # C1 (TOD-54): page «Пристрої» → «Калібрування»
            device = event.payload.get("device_id") or event.device_id
            self.calibration[device] = {**event.payload, "device_id": device, "location_id": event.location_id,
                                        "at": event.timestamp}
        if event.type == "hfs_risk":              # TOD-70: /rules?location= highlights the last decision's rules
            self.hfs_last[event.location_id] = {**event.payload, "at": event.timestamp}
        if event.type == "device_health":         # TOD-68: device trust (health factor)
            self.health[event.payload.get("device_id") or event.device_id] = event.payload
        if event.type == "mic_state":
            self.mic_state = event.payload.get("state")
        elif event.type.startswith("identity_") and self.registry is not None:
            self.registry.poll()
        elif event.type == "device_updated":
            self.node_hub.forward_to_edge(event)  # a location / enabled change for a Pi's device
        self.recent.append(data)
        if self.loop is not None and self.clients:
            asyncio.run_coroutine_threadsafe(self.broadcast(data), self.loop)

    async def broadcast(self, data: str) -> None:
        for websocket in list(self.clients):
            try:
                await websocket.send_text(data)
            except Exception:
                self.clients.discard(websocket)

    def status(self) -> Dict[str, Any]:
        import psutil

        now = time.time()
        modules = {name: {**{k: v for k, v in hb.items() if k not in ("module", "at")},
                          "alive": now - hb["at"] <= HEARTBEAT_ALIVE_SEC, "age_sec": round(now - hb["at"], 1)}
                   for name, hb in sorted(self.heartbeats.items())}
        memory = psutil.virtual_memory()
        return {"modules": modules,
                "mic_state": self.mic_state or self.heartbeats.get("audio", {}).get("mic_state"),
                "video_fps": self._vision().get("frame_fps"),
                "yolo_fps": self._vision().get("yolo_fps"),
                "cpu_temp_c": cpu_temperature(), "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_used_mb": round((memory.total - memory.available) / 1e6),
                "ram_total_mb": round(memory.total / 1e6),
                "uptime_sec": round(now - self.started),
                "gas_limits": self._gas_limits(),                        # TOD-53: C_crit / LEL in vol %
                "mode": self.mode["mode"]}                               # TOD-52: autonomous | multiagent


    def _gas_limits(self) -> Dict[str, Dict[str, Any]]:
        """G1 (TOD-53): {gas or alias: {c_crit_pct, lel_pct}} of config/gases.yaml for the gas chart (vol %)"""
        if getattr(self, "_limits", None) is None:
            from modules.hfs.gas_normalize import GasTable, UnitError
            path = ((self.config.get("hfs") or {}).get("gas") or {}).get("gases", "config/gases.yaml")
            limits: Dict[str, Dict[str, Any]] = {}
            try:
                table = GasTable.load(path)
                for alias, name in table._names.items():
                    substance = table.substances[name]
                    try:
                        limits[alias] = {"c_crit_pct": round(substance.c_crit_in("vol_pct"), 6),
                                         "lel_pct": substance.lel_pct, "name_uk": substance.name_uk}
                    except UnitError:                       # particles have no vol %
                        continue
            except OSError:
                pass
            self._limits = limits
        return self._limits

    def _vision(self) -> Dict[str, Any]:
        """Heartbeat of the vision module (single camera) or the first camera pipeline (``vision@<device>``)."""
        if "vision" in self.heartbeats:
            return self.heartbeats["vision"]
        return next((hb for name, hb in sorted(self.heartbeats.items()) if name.startswith("vision@")), {})


def placeholder_jpeg(text: str = "no camera") -> bytes:
    import cv2
    import numpy as np

    image = np.full((240, 320, 3), 30, np.uint8)
    cv2.putText(image, text, (90, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160, 160, 160), 2)
    return cv2.imencode(".jpg", image)[1].tobytes()


async def mjpeg_frames(vision: Dict[str, Any], fps: float, max_frames: Optional[int] = None):
    """
    MJPEG parts from the vision shared buffer: only new frames, at most `fps` per second; a placeholder until
    the camera has written its first frame.

    :param max_frames: stop after this many parts (tests); endless when None
    """
    from modules.vision.shared_frame import SharedFrameBuffer

    buffer, last_id, idle, sent = None, 0, placeholder_jpeg(), 0
    width, height = vision.get("resolution", [640, 480])
    try:
        while max_frames is None or sent < max_frames:
            jpeg = None
            if buffer is None and vision.get("shared_buffer"):
                try:
                    buffer = SharedFrameBuffer.attach(vision["shared_buffer"], width, height)
                except FileNotFoundError:
                    buffer = None
            if buffer is not None:
                frame = buffer.read_annotated()
                if frame is not None and frame[0] != last_id:
                    last_id, jpeg = frame[0], frame[2]
            if jpeg is None and last_id == 0:
                jpeg = idle
            if jpeg is not None:
                sent += 1
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                       + b"\r\n\r\n" + jpeg + b"\r\n")
            await asyncio.sleep(1.0 / fps)
    finally:
        if buffer is not None:
            buffer.close()


def person_json(person: Dict[str, Any]) -> Dict[str, Any]:
    def iso(ts):
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else None
    return {"person_id": person["person_id"], "display_name": person["display_name"], "is_known": person["is_known"],
            "face_samples": person["face_samples"], "voice_samples": person["voice_samples"],
            "has_thumbnail": person["has_thumbnail"], "created_at": iso(person["created_at"]),
            "last_seen": iso(person["last_seen"]), "last_location": person["last_location"]}


def create_app(state: DashboardState, config: Dict[str, Any]):
    from fastapi import Body, Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
    from fastapi.responses import FileResponse, Response, StreamingResponse
    from fastapi.security import HTTPBasic, HTTPBasicCredentials

    from core.identity import NameTaken

    cfg = config.get("dashboard", {})
    user, password = cfg.get("user"), cfg.get("password")
    fps = float(cfg.get("dashboard_fps", 8))
    history = int(cfg.get("history_events", 200))
    log_dir = config.get("logging", {}).get("dir", "logs")
    aggregator = config.get("aggregator", {})
    export_dir = aggregator.get("export_dir", "exports")
    outbox_path = aggregator.get("outbox_path", os.path.join(export_dir, "outbox.db"))
    incidents_dir = (aggregator.get("incidents") or {}).get("dir", os.path.join(export_dir, "incidents"))
    vision = config.get("vision", {})
    security = HTTPBasic(auto_error=False)

    viewers = parse_viewers(cfg.get("viewers"))            # TOD-52: read-only accounts

    def same(a: str, b: str) -> bool:
        return secrets.compare_digest(a.encode(), str(b).encode())

    def role_of(username: str, secret: str) -> Optional[str]:
        """:return: admin (DASHBOARD_USER) | viewer (DASHBOARD_VIEWERS) | None"""
        if user and password and same(username, user) and same(secret, password):
            return "admin"
        if username in viewers and same(secret, viewers[username]):
            return "viewer"
        return None

    def auth(request: Request,
             credentials: Annotated[Optional[HTTPBasicCredentials], Depends(security)] = None) -> None:
        if not (user and password):
            if request.url.scheme == "https":  # the LAN-facing node server: never an open dashboard
                raise HTTPException(status.HTTP_401_UNAUTHORIZED, "set DASHBOARD_USER / DASHBOARD_PASS in .env to "
                                    "use the dashboard over the network")
            request.state.role = "admin"       # no credentials configured: bound to 127.0.0.1, the local operator
            return
        role = role_of(credentials.username, credentials.password) if credentials is not None else None
        if role is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, headers={"WWW-Authenticate": 'Basic realm="dashboard"'})
        request.state.role = role

    def admin(request: Request) -> None:
        """Only the admin may change how the system decides (TOD-52)."""
        if getattr(request.state, "role", None) != "admin":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "only the admin can do this")

    app = FastAPI(title="IoT security dashboard", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", dependencies=[Depends(auth)])
    async def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/status", dependencies=[Depends(auth)])
    async def api_status():
        return state.status()

    @app.get("/api/snapshot/{snapshot_id}", dependencies=[Depends(auth)])
    async def api_snapshot(snapshot_id: str):
        if not os.path.exists(outbox_path):
            raise HTTPException(404, "no outbox yet")
        with sqlite3.connect(f"file:{outbox_path}?mode=ro", uri=True) as db:
            row = db.execute("SELECT payload_json, digest, status, trigger FROM outbox WHERE id = ?",
                             (snapshot_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown snapshot")
        return {"id": snapshot_id, "status": row[2], "trigger": row[3], "digest_sent_to_gpt": row[1],
                "snapshot": json.loads(row[0])}

    @app.get("/api/incident/{incident_id}", dependencies=[Depends(auth)])
    async def api_incident(incident_id: str):
        name = os.path.basename(incident_id)
        path = os.path.join(incidents_dir, f"{name}.zip")
        if not os.path.isfile(path):
            raise HTTPException(404, "unknown incident (still recording, or deleted by the size cap)")
        return FileResponse(path, media_type="application/zip", filename=f"{name}.zip")

    # --- identity registry (F9): the single place to rename / merge / delete people ---------------------------------

    def registry():
        if state.registry is None:
            raise HTTPException(503, "identity registry not available")
        state.registry.poll()
        return state.registry

    def person_or_404(person_id: str) -> str:
        pid = registry().resolve(person_id)
        if pid is None:
            raise HTTPException(404, "unknown person")
        return pid

    @app.get("/api/persons", dependencies=[Depends(auth)])
    def api_persons():
        reg = registry()
        aliases = {pid: reg.resolve(pid) for pid, p in reg.persons.items() if p["merged_into"] and reg.resolve(pid)}
        return {"persons": [person_json(p) for p in reg.list_persons()], "aliases": aliases}

    # --- F14: possible duplicates (review queue of modules.vision.dedup) + merge history with undo ------------------

    def duplicate_json(reg, candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        a, b = reg.get(candidate["person_a"]), reg.get(candidate["person_b"])
        if a is None or b is None:
            return None
        return {"id": candidate["id"], "score": candidate["score"], "evidence": candidate["evidence"],
                "a": person_json(a), "b": person_json(b)}

    @app.get("/api/persons/duplicates", dependencies=[Depends(auth)])
    def api_duplicates():
        reg = registry()
        items = [d for d in (duplicate_json(reg, c) for c in reg.candidates()) if d]
        return {"duplicates": items, "count": len(items)}

    @app.post("/api/persons/duplicates/scan", dependencies=[Depends(auth)])
    def api_duplicates_scan():
        from modules.vision.dedup import DedupConfig, DedupJob

        reg = registry()
        cfg = DedupConfig.from_dict(config.get("identity", {}).get("dedup"))
        report = DedupJob(reg, cfg, publish=reg.publish).run()
        return {"merged": len(report["merged"]), "queued": len(report["queued"]), "deleted": len(report["deleted"])}

    @app.post("/api/persons/duplicates/{candidate_id}/merge", dependencies=[Depends(auth)])
    def api_duplicate_merge(candidate_id: int, request: Request):
        try:
            event = registry().accept_candidate(candidate_id, by=user_of(request))
        except KeyError as e:
            raise HTTPException(404, "no such pending duplicate") from e
        return {"merged_into": event.payload["person_id"], "event_id": event.payload.get("event_id")}

    @app.post("/api/persons/duplicates/{candidate_id}/reject", dependencies=[Depends(auth)])
    def api_duplicate_reject(candidate_id: int, request: Request):
        try:
            registry().reject_candidate(candidate_id, by=user_of(request))
        except KeyError as e:
            raise HTTPException(404, "no such pending duplicate") from e
        return {"rejected": candidate_id}

    @app.get("/api/identity/merges", dependencies=[Depends(auth)])
    def api_merges(limit: int = 30):
        reg = registry()
        return {"merges": [{"event_id": m["event_id"], "ts": m["ts"], "action": m["action"],
                            "target_id": m["person_id"], "target_name": reg.name(m["person_id"], m.get("target_name")),
                            "source_name": m.get("source_name"), "score": m.get("score"),
                            "moved": len(m.get("moved_face", [])), "dropped": len(m.get("dropped_face", []))
                            + len(m.get("evicted_face", [])), "undone": m["undone"], "undoable": m["undoable"]}
                           for m in reg.merges(min(max(1, limit), 200))]}

    @app.post("/api/identity/merges/{event_id}/undo", dependencies=[Depends(auth)])
    def api_merge_undo(event_id: int, request: Request):
        try:
            event = registry().unmerge(event_id, by=user_of(request))
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return {"restored": event.payload["source_id"], "target": event.payload["person_id"]}

    @app.get("/api/persons/{person_id}/thumbnail", dependencies=[Depends(auth)])
    def api_thumbnail(person_id: str):
        path = registry().thumbnail(person_or_404(person_id))
        if path is None:
            return Response(placeholder_jpeg("no photo"), media_type="image/jpeg")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.patch("/api/persons/{person_id}", dependencies=[Depends(auth)])
    def api_rename(person_id: str, display_name: Annotated[str, Body(embed=True)]):
        pid = person_or_404(person_id)
        try:
            registry().rename(pid, display_name)
        except NameTaken as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return person_json(registry().get(pid))

    @app.post("/api/persons/{person_id}/merge", dependencies=[Depends(auth)])
    def api_merge(person_id: str, target_id: Annotated[str, Body(embed=True)]):
        source, target = person_or_404(person_id), person_or_404(target_id)
        try:
            registry().merge(source, target)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return person_json(registry().get(target))

    @app.delete("/api/persons/{person_id}", dependencies=[Depends(auth)])
    def api_delete(person_id: str):
        registry().delete(person_or_404(person_id))
        return {"deleted": person_id}

    # --- devices (F11) ------------------------------------------------------------------------------------------

    def devices():
        if state.devices is None:
            raise HTTPException(503, "device registry not available")
        return state.devices

    trust_state: Dict[str, Any] = {"board": None}

    def trust_board():
        """TOD-68: calibration status from the store + device trust, the same in every mode"""
        if trust_state["board"] is None:
            from core.device_trust import DeviceTrustBoard

            trust_state["board"] = DeviceTrustBoard(config)
        return trust_state["board"]

    def device_json(device: Dict[str, Any]) -> Dict[str, Any]:
        module = f"{'vision' if device['kind'] == 'camera' else 'audio'}@{device['device_id']}"
        heartbeat = state.heartbeats.get(module) or (state.heartbeats.get("gas") if device["kind"] == "gas" else None)
        alive = bool(heartbeat) and time.time() - heartbeat["at"] <= HEARTBEAT_ALIVE_SEC
        return {**{k: device[k] for k in ("device_id", "node_id", "kind", "transport", "name", "location_id",
                                          "enabled", "status", "last_seen", "created_at", "archived")},
                "replaces": device["info"].get("replaces"), "replaced_by": device["info"].get("replaced_by"),
                "running": alive, "fps": (heartbeat or {}).get("frame_fps"),
                "mic_state": (heartbeat or {}).get("mic_state"),
                **({"sound": {k: heartbeat.get(k) for k in ("signal", "signal_error", "loudness_db", "last_text",
                                                             "last_text_at")}}
                   if device["kind"] == "mic" and heartbeat else {})}

    @app.get("/api/devices", dependencies=[Depends(auth)])
    def api_devices():
        reg = devices()
        from core.tls import lan_ip

        port = config.get("network", {}).get("node_port", 8443)
        out = []
        board = trust_board()
        records = board.records_by_device()
        for device in reg.list_devices(include_archived=True):
            item = device_json(device)
            if device["kind"] in ("camera", "mic", "gas"):
                item.update(board.device(device, state.calibration.get(device["device_id"]),
                                         state.health.get(device["device_id"]), records))
            if not device["archived"]:              # TOD-67: an old device this one probably replaced
                item["replace_candidates"] = [{"device_id": c["device_id"], "name": c["name"],
                                               "location_id": c["location_id"], "last_seen": c["last_seen"],
                                               "archived": c["archived"]}
                                              for c in reg.replacement_candidates(device["device_id"])]
            out.append(item)
        return {"devices": out, "locations": reg.list_locations(), "removed": reg.removed()[:100],
                "node_url": f"https://{lan_ip()}:{port}/node" if port else None}

    @app.patch("/api/devices/{device_id}", dependencies=[Depends(auth)])
    def api_device_update(device_id: str, location_id: Annotated[Optional[str], Body()] = None,
                          name: Annotated[Optional[str], Body()] = None,
                          enabled: Annotated[Optional[bool], Body()] = None):
        try:
            return device_json(devices().update(device_id, location_id=location_id, name=name, enabled=enabled))
        except KeyError as e:
            raise HTTPException(404, "unknown device") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    # --- TOD-67: delete, archive, replace (admin) ---------------------------------------------------------------

    def device_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as e:
            raise HTTPException(404, "unknown device") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.delete("/api/devices/{device_id}", dependencies=[Depends(auth), Depends(admin)])
    def api_device_delete(device_id: str, request: Request):
        """Deletes a device that is not connected; history keeps its name (``removed`` of /api/devices)."""
        return device_json(device_call(devices().delete, device_id, by=user_of(request)))

    @app.post("/api/devices/{device_id}/archive", dependencies=[Depends(auth), Depends(admin)])
    def api_device_archive(device_id: str, archived: Annotated[bool, Body(embed=True)] = True):
        return device_json(device_call(devices().archive, device_id, archived))

    @app.post("/api/devices/{device_id}/replace", dependencies=[Depends(auth), Depends(admin)])
    def api_device_replace(device_id: str, request: Request, old_id: Annotated[str, Body()],
                           calibration: Annotated[bool, Body()] = True,
                           old: Annotated[str, Body()] = "archive"):
        """``device_id`` takes the place of ``old_id``: location, enabled, optionally the calibration; the old one
        is archived or deleted."""
        new, previous = device_call(devices().replace, device_id, old_id, by=user_of(request), old_action=old)
        copied = None
        if calibration:
            copied = transfer_calibration(previous, new)
        return {"device": device_json(new), "old": {"device_id": old_id, "action": old},
                "calibration": copied}

    def transfer_calibration(old: Dict[str, Any], new: Dict[str, Any]) -> Optional[str]:
        """:return: the new device's calibration uid when the old one had a stored calibration"""
        from core.sensor_calibration import CalibrationStore, device_uid

        store = CalibrationStore.from_config(config)
        record = store.load(device_uid(old["kind"], old["device_id"]))
        if record is None:
            return None
        uid = device_uid(new["kind"], new["device_id"])
        store.save(uid, new["kind"], new["device_id"], record["values"], f"transferred from {old['device_id']}",
                   environment=record.get("environment"), by="dashboard (replace)")
        return uid

    # --- locations + notifications (F12) -------------------------------------------------------------------------

    def locations():
        if state.locations is None:
            raise HTTPException(503, "location registry not available")
        return state.locations

    def location_json(location: Dict[str, Any]) -> Dict[str, Any]:
        summary = state.summaries.get(location["location_id"], {})
        return {**location, "state": summary.get("state", "safe"), "summary": summary or None}

    def user_of(request: Request) -> str:
        header = request.headers.get("authorization", "")
        try:
            return base64.b64decode(header.split(" ", 1)[1]).decode().partition(":")[0] or "dashboard"
        except Exception:
            return "dashboard"

    def acked(location_id: str, by: str, notification_id: Optional[str] = None) -> None:
        if state.publish is not None:
            from core.events import make_event

            state.publish(make_event("system", "notification_acked", {"location_id": location_id, "by": by,
                                                                       "id": notification_id},
                                     location_id=location_id))

    @app.get("/api/locations", dependencies=[Depends(auth)])
    def api_locations():
        locations().poll()
        return {"locations": [location_json(loc) for loc in locations().list()]}

    @app.post("/api/locations", dependencies=[Depends(auth)])
    def api_add_location(name: Annotated[str, Body()], icon: Annotated[str, Body()] = "",
                         order: Annotated[Optional[int], Body()] = None,
                         rules: Annotated[Optional[Dict[str, Any]], Body()] = None):
        try:
            return location_json(locations().create(name, order, icon, rules))
        except ValueError as e:
            raise HTTPException(422 if not name.strip() else 409, str(e)) from e

    @app.patch("/api/locations/{location_id}", dependencies=[Depends(auth)])
    def api_update_location(location_id: str, name: Annotated[Optional[str], Body()] = None,
                            icon: Annotated[Optional[str], Body()] = None,
                            order: Annotated[Optional[int], Body()] = None,
                            rules: Annotated[Optional[Dict[str, Any]], Body()] = None):
        try:
            return location_json(locations().update(location_id, name, order, icon, rules))
        except KeyError as e:
            raise HTTPException(404, "unknown location") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.delete("/api/locations/{location_id}", dependencies=[Depends(auth)])
    def api_delete_location(location_id: str):
        try:
            moved = locations().delete(location_id)
        except KeyError as e:
            raise HTTPException(404, "unknown location") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        state.summaries.pop(location_id, None)
        return {"deleted": location_id, "devices_moved_to_unassigned": moved}

    @app.post("/api/locations/reorder", dependencies=[Depends(auth)])
    def api_reorder(order: Annotated[List[str], Body(embed=True)]):
        return {"locations": [location_json(loc) for loc in locations().reorder(order)]}

    @app.get("/api/locations/{location_id}/summary", dependencies=[Depends(auth)])
    def api_location_summary(location_id: str):
        if location_id not in state.summaries:
            raise HTTPException(404, "no summary yet")
        return state.summaries[location_id]

    @app.post("/api/locations/{location_id}/ack", dependencies=[Depends(auth)])
    def api_ack_location(location_id: str, request: Request):
        by = user_of(request)
        count = state.notifications.ack_location(location_id, by) if state.notifications is not None else 0
        acked(location_id, by)
        return {"acknowledged": location_id, "notifications": count, "by": by}

    @app.get("/api/notifications", dependencies=[Depends(auth)])
    def api_notifications(unacked: bool = False, limit: int = 100):
        if state.notifications is None:
            raise HTTPException(503, "notifications not available")
        return {"notifications": state.notifications.list(unacked=unacked, limit=min(limit, 500))}

    @app.post("/api/notifications/{notification_id}/ack", dependencies=[Depends(auth)])
    def api_ack_notification(notification_id: str, request: Request):
        if state.notifications is None:
            raise HTTPException(503, "notifications not available")
        by = user_of(request)
        note = state.notifications.ack(notification_id, by)
        if note is None:
            raise HTTPException(404, "unknown notification")
        acked(note["location_id"], by, notification_id)
        return note

    # --- trust registry (F23 / TOD-34): read-only here, the router writes; feedback goes back as an event --------
    registry_db = config.get("trust", {}).get("registry_db", "data/trust_registry.db")

    def trust_db() -> str:
        if not os.path.isfile(registry_db):
            raise HTTPException(503, "trust registry not available yet (the orchestrator creates it)")
        return registry_db

    @app.get("/api/trust", dependencies=[Depends(auth)])
    def api_trust():
        from modules.trust.registry import read_channels

        channels = read_channels(trust_db())
        if state.devices is not None:               # TOD-67: deleted / archived devices are not listed
            active = state.devices.active_ids()
            channels = [c for c in channels if not str(c.get("device_id") or "").startswith(("camera-", "mic-", "gas-"))
                        or c["device_id"] in active]
        return {"channels": channels}

    @app.get("/api/trust/history", dependencies=[Depends(auth)])
    def api_trust_history(channel_id: str, limit: int = 500):
        from modules.trust.registry import read_history

        return {"channel_id": channel_id, "history": read_history(trust_db(), channel_id, min(limit, 5000))}

    @app.post("/api/trust/feedback", dependencies=[Depends(auth)])
    def api_trust_feedback(body: Dict[str, Any], request: Request):
        channel_id = str(body.get("channel_id") or "")
        verdict = body.get("verdict")
        if "/" not in channel_id or (verdict not in ("confirm", "refute") and body.get("corrected") is None):
            raise HTTPException(400, "channel_id and verdict confirm / refute (or original + corrected) required")
        if state.publish is None:
            raise HTTPException(503, "event bus not available")
        from core.events import make_event

        payload = {"channel_id": channel_id, "verdict": verdict, "by": user_of(request),
                   "reason": str(body.get("reason") or "")[:200]}
        for key in ("original", "corrected", "event_id"):
            if body.get(key) is not None:
                payload[key] = str(body[key])[:2000]
        state.publish(make_event("system", "trust_feedback", payload))
        return {"accepted": True, **payload}

    # --- M1 (TOD-52): mode switch (admin only), per-location overrides, fallback, audit ---------------------------
    @app.get("/api/mode", dependencies=[Depends(auth)])
    def api_mode(request: Request):
        from core.mode import LABEL_UK, store_of

        effective = {loc: s.get("mode") for loc, s in state.summaries.items() if s.get("mode")}
        fallback = [{"location_id": loc, "name": state.summaries[loc].get("name", loc), "reason": m.get("reason")}
                    for loc, m in effective.items() if m.get("effective") != m.get("requested")]
        return {**state.mode, "labels": LABEL_UK, "role": getattr(request.state, "role", None),
                "effective": effective, "fallback": fallback, "history": store_of(config).history(10)}

    @app.post("/api/mode", dependencies=[Depends(auth), Depends(admin)])
    def api_mode_switch(body: Dict[str, Any], request: Request):
        from core.events import make_event
        from core.mode import normalise

        try:
            mode = normalise(body.get("mode"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if body.get("confirm") is not True:
            raise HTTPException(400, "confirm: true required (the dashboard asks first)")
        location = body.get("location_id") or None
        if location and state.locations is not None and location not in {
                loc["location_id"] for loc in state.locations.list()}:
            raise HTTPException(404, f"unknown location {location!r}")
        if state.publish is None:
            raise HTTPException(503, "event bus not available")
        payload = {"mode": mode, "location_id": location, "by": user_of(request)}
        state.publish(make_event("system", "mode_control", payload))
        return {"accepted": True, **payload}

    # --- C1 (TOD-54): persistent sensor calibration — status, recalibrate (device / location), cancel, restore ---
    from core.sensor_calibration import CalibrationStore

    calibration_store = CalibrationStore.from_config(config)

    @app.get("/api/calibration", dependencies=[Depends(auth)])
    def api_calibration(request: Request):
        devices = {d["device_id"]: d for d in (state.devices.list_devices(include_archived=True)
                                               if state.devices is not None else [])}
        rows = []
        for device_id, status_ in sorted(state.calibration.items()):
            if state.devices is not None and (device_id not in devices or devices[device_id]["archived"]):
                continue                            # TOD-67: deleted / archived devices are not listed
            device = devices.get(device_id) or {}
            rows.append({**status_, "name": device.get("name") or device_id,
                         "location_id": device.get("location_id") or status_.get("location_id")})
        records = calibration_store.records()
        if state.devices is not None:
            active = state.devices.active_ids()
            records = [r for r in records if not r.get("device_id") or r["device_id"] in active]
            board = trust_board()
            stored = board.records_by_device()
            for device in state.devices.list_devices():         # TOD-68: known without a live status (restart,
                if device["device_id"] in state.calibration or device["kind"] not in ("camera", "mic", "gas"):
                    continue                                    # module not running): the stored state
                info = board.device(device, None, None, stored)["calibration"]
                record = stored.get(device["device_id"]) or {}
                rows.append({"device_id": device["device_id"], "uid": record.get("uid"), "kind": device["kind"],
                             "name": device["name"], "location_id": device["location_id"], "status": info["status"],
                             "text": info["text"] + (f" ({info['date'][:10]})" if info["date"] else ""),
                             "source": "stored" if record else "new", "date": info["date"],
                             "age_days": info["age_days"], "stored_only": True})
        return {"devices": rows, "records": records, "role": getattr(request.state, "role", None)}

    def calibration_targets(body: Dict[str, Any]) -> List[str]:
        if body.get("device_id"):
            return [str(body["device_id"])]
        location = body.get("location_id")
        if location:
            ids = [d for d, s in state.calibration.items() if s.get("location_id") == location]
            if state.devices is not None:
                ids += [d["device_id"] for d in state.devices.list_devices() if d.get("location_id") == location
                        and d["device_id"] in state.calibration]
            return sorted(set(ids))
        raise HTTPException(400, "device_id or location_id required")

    def calibration_control(action: str, ids: List[str], request: Request, **extra) -> Dict[str, Any]:
        from core.events import make_event

        if state.publish is None:
            raise HTTPException(503, "event bus not available")
        if not ids:
            raise HTTPException(404, "no calibrated devices there")
        payload = {"action": action, "device_ids": ids, "by": user_of(request), **extra}
        state.publish(make_event("system", "calibration_control", payload))
        return {"accepted": True, **payload}

    @app.post("/api/calibration/recalibrate", dependencies=[Depends(auth), Depends(admin)])
    def api_calibration_recalibrate(body: Dict[str, Any], request: Request):
        if body.get("confirm") is not True:
            raise HTTPException(400, "confirm: true required (the dashboard shows the instructions first)")
        return calibration_control("recalibrate", calibration_targets(body), request)

    @app.post("/api/calibration/cancel", dependencies=[Depends(auth), Depends(admin)])
    def api_calibration_cancel(body: Dict[str, Any], request: Request):
        return calibration_control("cancel", calibration_targets(body), request)

    @app.post("/api/calibration/restore", dependencies=[Depends(auth), Depends(admin)])
    def api_calibration_restore(body: Dict[str, Any], request: Request):
        if body.get("confirm") is not True:
            raise HTTPException(400, "confirm: true required")
        try:
            record = calibration_store.restore(str(body.get("uid")), int(body.get("index", 0)), user_of(request))
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e)) from e
        device = record.get("device_id")
        return calibration_control("reload", [device] if device else [], request, uid=record.get("uid"),
                                   date=record.get("date"))

    # --- A7 (TOD-48): gas sensors found by the gas module (gas.mode drivers); driver choice for unknown devices ---
    gas_cfg = config.get("gas") or {}

    @app.get("/api/gas_sensors", dependencies=[Depends(auth)])
    def api_gas_sensors():
        path = gas_cfg.get("sensors_state", "data/gas_sensors.json")
        if not os.path.isfile(path):
            raise HTTPException(503, "no gas sensor discovery yet (gas.mode: drivers)")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    @app.post("/api/gas_sensors/choice", dependencies=[Depends(auth)])
    def api_gas_sensor_choice(body: Dict[str, Any], request: Request):
        from drivers.gas.discovery import save_choice

        key, driver = str(body.get("key") or ""), str(body.get("driver") or "")
        options = body.get("options")
        if not key or (options is not None and not isinstance(options, dict)):
            raise HTTPException(400, "key, driver and optional options {} required")
        try:
            choice = save_choice(key, driver, options, gas_cfg.get("sensors_config", "config/sensors.yaml"),
                                 by=user_of(request))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if state.publish is not None:
            from core.events import make_event

            state.publish(make_event("system", "gas_sensor_choice", {"key": key, "driver": driver,
                                                                     "by": user_of(request)}))
        return {"saved": True, "key": key, **choice}

    # --- B2 (TOD-49): agents — status from the agents module, switches go back as agent_control events ----------
    @app.get("/api/agents", dependencies=[Depends(auth)])
    def api_agents():
        if state.agents is None:
            raise HTTPException(503, "agents module not running (agents.enabled in config.yaml)")
        return {**state.agents, "age_sec": round(time.time() - state.agents_at, 1)}

    @app.post("/api/agents/{name}", dependencies=[Depends(auth)])
    def api_agent_switch(name: str, body: Dict[str, Any], request: Request):
        if not isinstance(body.get("enabled"), bool):
            raise HTTPException(400, "enabled: true / false required")
        known = {a["name"]: a for a in (state.agents or {}).get("agents", [])}
        if name not in known:
            raise HTTPException(404, f"unknown agent {name!r}")
        if known[name].get("required") and not body["enabled"]:
            raise HTTPException(409, f"{name} is required and cannot be switched off")
        if state.publish is None:
            raise HTTPException(503, "event bus not available")
        from core.events import make_event

        payload = {"agent": name, "enabled": body["enabled"], "by": user_of(request)}
        state.publish(make_event("system", "agent_control", payload))
        return {"accepted": True, **payload}

    # --- F26 (TOD-37): rule governance, read-only (changes go through python -m tools.rules approve) -------------
    rules_cfg = config.get("rules") or {}

    @app.get("/rules", dependencies=[Depends(auth)])
    async def rules_page(location: Optional[str] = None):
        """TOD-70: every rule table of the autonomous system from the live configs (read-only); ``location`` marks
        the rules that fired in that location's latest decision"""
        from fastapi.responses import HTMLResponse

        from tools.make_rules_page import fired_of, page

        hfs = config.get("hfs") or {}
        directory = (hfs.get("v2") or {}).get("dir", os.path.join("config", "fuzzy", "v2"))
        gases = (hfs.get("gas") or {}).get("gases", os.path.join("config", "gases.yaml"))
        last = state.hfs_last.get(location) if location else None
        note = ""
        if location:
            note = (f"Локація {location}: підсвічено правила, що спрацювали в останньому рішенні ({last.get('at')}, "
                    f"R = {last.get('level')})." if last else f"Локація {location}: рішень ще не було.")
        text = await asyncio.to_thread(page, directory, gases, fired_of(last), " (живі налаштування системи)", note)
        return HTMLResponse(text)

    @app.get("/api/rules", dependencies=[Depends(auth)])
    def api_rules():
        from core.fuzzy import load_yaml
        from core.fuzzy.governance import rules_table, short, version_hash
        from modules.llm.rule_stats import read_stats

        fuzzy = config.get("trust", {}).get("fuzzy_config", "config/fuzzy.yaml")
        data = load_yaml(fuzzy)
        version = version_hash(data)
        rules_dir = rules_cfg.get("dir", "data/rules")
        changelog = []
        path = os.path.join(rules_dir, "changelog.jsonl")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                changelog = [json.loads(line) for line in f if line.strip()]
        stats = {r["rule_id"]: r for r in read_stats(rules_cfg.get("stats_db", "data/rules/firing.db"), short(version))}
        rules = [{**row, **{k: (stats.get(row["id"]) or {}).get(k, 0) for k in ("fired", "confirmed", "rejected")}}
                 for row in rules_table(data)]
        return {"version": version, "short": short(version),
                "registered": os.path.isfile(os.path.join(rules_dir, "versions", f"{version}.yaml")),
                "rules": rules, "changelog": changelog[::-1][:100]}

    # --- F27 (TOD-38): GPT rule suggestions — a separate review store, not the live feed, no events --------------
    suggestions_lock = threading.Lock()
    suggestions_state: Dict[str, Any] = {"store": None, "sending": set()}

    def suggestion_store():
        with suggestions_lock:
            if suggestions_state["store"] is None:
                from modules.rules.suggester import store_from_config

                suggestions_state["store"] = store_from_config(config)
            return suggestions_state["store"]

    def fuzzy_path() -> str:
        return config.get("trust", {}).get("fuzzy_config", "config/fuzzy.yaml")

    def review_call(fn, *args):
        from modules.rules.review import ReviewError

        try:
            return fn(*args)
        except ReviewError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/suggestions", dependencies=[Depends(auth)])
    def api_suggestions(status: Optional[str] = None, location: Optional[str] = None,
                        confidence: Optional[str] = None, min_support: int = 1):
        from modules.rules.review import mark_approved

        store = suggestion_store()
        mark_approved(store, rules_cfg.get("dir", "data/rules"))
        return {"suggestions": store.list(status, location, confidence, min_support),
                "sending": sorted(suggestions_state["sending"])}

    @app.get("/api/suggestions/{suggestion_id}", dependencies=[Depends(auth)])
    def api_suggestion(suggestion_id: int):
        store = suggestion_store()
        item = store.get(suggestion_id)
        if item is None:
            raise HTTPException(404, "no such suggestion")
        item["cases"] = store.outcomes(ids=item["supporting_cases"] or [-1], limit=50)
        item["sending"] = suggestion_id in suggestions_state["sending"]
        return item

    @app.post("/api/suggestions/{suggestion_id}/validate", dependencies=[Depends(auth)])
    def api_suggestion_validate(suggestion_id: int, body: Dict[str, Any]):
        from modules.rules.suggester import validate_rule

        item = api_suggestion(suggestion_id)
        return validate_rule(str(body.get("rule") or ""), str(body.get("location") or item["location"]),
                             fuzzy_path(), item.get("new_variable_needed"))

    @app.post("/api/suggestions/{suggestion_id}/reject", dependencies=[Depends(auth)])
    def api_suggestion_reject(suggestion_id: int, body: Dict[str, Any], request: Request):
        from modules.rules.review import reject

        return review_call(reject, suggestion_store(), suggestion_id, user_of(request),
                           str(body.get("reason") or ""))

    @app.post("/api/suggestions/{suggestion_id}/edit", dependencies=[Depends(auth)])
    def api_suggestion_edit(suggestion_id: int, body: Dict[str, Any], request: Request):
        from modules.rules.review import edit

        if not str(body.get("rule") or "").strip():
            raise HTTPException(400, "rule required")
        return review_call(edit, suggestion_store(), suggestion_id, str(body["rule"]), user_of(request),
                           fuzzy_path(), body.get("location") or None)

    @app.post("/api/suggestions/{suggestion_id}/send", dependencies=[Depends(auth)])
    def api_suggestion_send(suggestion_id: int, request: Request):
        """Checks + regression gate take a while: run in a thread, the page polls the suggestion."""
        from modules.rules.review import send_to_approval

        store, by = suggestion_store(), user_of(request)
        item = api_suggestion(suggestion_id)
        if not item["validator_report"].get("valid"):
            raise HTTPException(409, "the rule does not validate — edit it first")
        with suggestions_lock:
            if suggestion_id in suggestions_state["sending"]:
                return {"started": False, "sending": True}
            suggestions_state["sending"].add(suggestion_id)

        def work():
            try:
                send_to_approval(store, suggestion_id, by, fuzzy_path(), rules_cfg.get("dir", "data/rules"),
                                 rules_cfg.get("gate_dataset", "data/eval/scripted"), rules_cfg.get("gate"))
            except Exception as e:  # shown on the page through gate_report
                store.update(suggestion_id, gate_report={"passed": False, "errors": [str(e)[:500]]})
            finally:
                suggestions_state["sending"].discard(suggestion_id)

        threading.Thread(target=work, name=f"suggestion-{suggestion_id}", daemon=True).start()
        return {"started": True, "sending": True}

    # --- L1 (TOD-63): danger-word lexicon — view / search / add / edit; readers reload the new version by themselves
    lexicon_lock = threading.Lock()
    lexicon_state: Dict[str, Any] = {"store": None, "reader": None}
    lexicon_cfg = config.get("lexicon") or {}

    def lexicon_store():
        from modules.audio.lexicon import DEFAULT_DB, DEFAULT_SEED
        from modules.audio.lexicon_store import SCHEMA, LexiconStore

        with lexicon_lock:
            if lexicon_state["store"] is None:
                lexicon_state["store"] = LexiconStore(lexicon_cfg.get("db") or DEFAULT_DB, lexicon_cfg.get(
                    "schema", SCHEMA), seed=lexicon_cfg.get("seed", DEFAULT_SEED))
            return lexicon_state["store"]

    def lexicon_reader():
        from modules.audio.lexicon import Lexicon

        store = lexicon_store()
        with lexicon_lock:
            if lexicon_state["reader"] is None:
                lexicon_state["reader"] = Lexicon.from_config({**lexicon_cfg, "db": store.path, "reload_sec": 0})
            return lexicon_state["reader"]

    def lexicon_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as e:
            raise HTTPException(404, "no such entry") from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/lexicon", dependencies=[Depends(auth)])
    def api_lexicon(q: str = "", lang: Optional[str] = None, category: Optional[str] = None, limit: int = 100,
                    offset: int = 0, context: Optional[str] = None):
        from modules.audio.lexicon_store import CONTEXTS

        store = lexicon_store()
        return {**store.search(q, lang or None, category or None, min(max(1, limit), 500), max(0, offset),
                               context or None),
                "categories": store.categories(), "contexts": list(CONTEXTS),
                "version": store.version(), "history": store.history(20)}

    @app.post("/api/lexicon", dependencies=[Depends(auth), Depends(admin)])
    def api_lexicon_add(body: Dict[str, Any], request: Request):
        return lexicon_call(lexicon_store().add, str(body.get("word") or ""), str(body.get("lang") or ""),
                            str(body.get("category") or ""), str(body.get("source") or ""), user_of(request),
                            gloss=str(body.get("gloss") or ""), level=body.get("level") or None,
                            note=str(body.get("note") or ""), shout=bool(body.get("shout")))

    @app.patch("/api/lexicon/{entry_id}", dependencies=[Depends(auth), Depends(admin)])
    def api_lexicon_update(entry_id: int, body: Dict[str, Any], request: Request):
        fields = {k: body[k] for k in ("level", "gloss", "sources", "note", "category") if k in body}
        return lexicon_call(lexicon_store().update, entry_id, user_of(request), **fields)

    @app.delete("/api/lexicon/{entry_id}", dependencies=[Depends(auth), Depends(admin)])
    def api_lexicon_delete(entry_id: int, request: Request):
        return lexicon_call(lexicon_store().delete, entry_id, user_of(request))

    @app.post("/api/lexicon/test", dependencies=[Depends(auth)])
    def api_lexicon_test(body: Dict[str, Any]):
        """:return: the lexicon's score of a phrase (the current version, as the microphones see it); ``loudness_db``
        = how loud it was said, dB above the background (shout-only words count only in a shout)"""
        loudness = body.get("loudness_db")
        return lexicon_reader().score(str(body.get("text") or "")[:500],
                                      None if loudness in (None, "") else float(loudness))

    # --- F25 (TOD-36): operator decision on GPT's escalation above the corridor -----------------------------------
    @app.post("/api/escalation/{review_id}", dependencies=[Depends(auth)])
    def api_escalation(review_id: str, body: Dict[str, Any], request: Request):
        if not isinstance(body.get("accepted"), bool):
            raise HTTPException(400, "accepted: true / false required")
        if state.publish is None:
            raise HTTPException(503, "event bus not available")
        review = None
        for data in reversed(state.recent):
            if review_id in data and '"escalation_review"' in data:
                candidate = Event.from_json(data)
                if candidate.type == "escalation_review" and candidate.payload.get("review_id") == review_id:
                    review = candidate
                    break
        from core.events import make_event

        location_id = (review.payload.get("location_id") if review else None) or body.get("location_id")
        payload = {"review_id": review_id, "accepted": body["accepted"], "by": user_of(request),
                   "reason": str(body.get("reason") or "")[:200],
                   "risk_level_llm": (review.payload.get("risk_level_llm") if review else None)
                   or body.get("risk_level_llm"), "location_id": location_id}
        state.publish(make_event("system", "escalation_resolved", payload,
                                 **({"location_id": location_id} if location_id else {})))
        return {"resolved": True, **payload}

    from dashboard.node import add_node_routes, preview_frames

    add_node_routes(app, state.node_hub, auth, STATIC_DIR)

    @app.get("/video", dependencies=[Depends(auth)])
    async def video(device: Optional[str] = None):
        if device and device in state.node_hub.previews:  # a Raspberry Pi camera: its previews (~ every 2 s)
            return StreamingResponse(preview_frames(state.node_hub, device, 2.0),
                                     media_type="multipart/x-mixed-replace; boundary=frame")
        source = vision
        if state.devices is not None and (device or config.get("network", {}).get("discovery")):
            from core.device_manager import buffer_name

            cameras = [d for d in state.devices.list_devices(kind="camera") if d["status"] == "online"]
            chosen = next((d for d in cameras if d["device_id"] == device), cameras[0] if cameras else None)
            if chosen is not None:
                source = {**vision, "shared_buffer": buffer_name(chosen["device_id"])}
        return StreamingResponse(mjpeg_frames(source, fps), media_type="multipart/x-mixed-replace; boundary=frame")

    def ws_allowed(websocket: WebSocket) -> bool:
        if not (user and password):
            return websocket.url.scheme != "wss"  # the LAN-facing node port never serves an open dashboard
        header = websocket.headers.get("authorization", "")
        try:
            username, _, secret = base64.b64decode(header.split(" ", 1)[1]).decode().partition(":")
        except Exception:
            return False
        return role_of(username, secret) is not None       # admin or viewer (TOD-52)

    # --- F13 control room: static app, history for detail views, one video WebSocket per page ---------------------

    @app.get("/static/{path:path}", dependencies=[Depends(auth)])
    async def static_file(path: str):
        full = os.path.realpath(os.path.join(STATIC_DIR, path))
        if not full.startswith(os.path.realpath(STATIC_DIR) + os.sep) or not os.path.isfile(full):
            raise HTTPException(404, "not found")
        media = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}.get(os.path.splitext(full)[1])
        return FileResponse(full, media_type=media, headers={"Cache-Control": "no-cache"})

    @app.get("/api/history", dependencies=[Depends(auth)])
    def api_history(location_id: Optional[str] = None, types: Optional[str] = None, since: Optional[str] = None,
                    limit: int = 1000):
        return {"events": query_history(log_dir, location_id, [t for t in (types or "").split(",") if t], since,
                                        max(1, min(limit, 5000)))}

    from dashboard.video import FrameCache, stream

    frames = FrameCache(tuple(vision.get("resolution", [640, 480])), state.node_hub.previews)

    @app.websocket("/ws/video")
    async def video_socket(websocket: WebSocket):
        if not ws_allowed(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            await stream(websocket, frames, float(cfg.get("grid_fps", 4)), float(cfg.get("focus_fps", 10)))
        except WebSocketDisconnect:
            pass

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        if not ws_allowed(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        state.loop = asyncio.get_running_loop()  # events from the module thread are scheduled on this loop
        for data in load_history(log_dir, history):
            await websocket.send_text(data)
        state.clients.add(websocket)
        try:
            while True:
                await websocket.receive_text()  # keeps the connection open; the page sends nothing
        except WebSocketDisconnect:
            pass
        finally:
            state.clients.discard(websocket)

    return app


class DashboardModule(BaseModule):
    name = "dashboard"
    source = "system"

    def __init__(self, event_queue, control_queue, config: Dict[str, Any]):
        super().__init__(event_queue, control_queue, config)
        self.state = DashboardState(config)
        self.server = None
        self.thread: Optional[threading.Thread] = None
        self.node_server = None
        self.node_thread: Optional[threading.Thread] = None
        self._announce_stop = threading.Event()

    def start_node_server(self, app) -> None:
        """HTTPS for phones / Pi agents on the LAN (``network.node_port``) + UDP announcements of the hub."""
        import uvicorn

        from core.tls import ensure_certificate, lan_ip
        from dashboard.node import announce

        network = self.config.get("network", {})
        port = network.get("node_port", 8443)
        if not port:
            return
        try:
            cert, key = ensure_certificate(network.get("tls_dir", "data/tls"))
        except Exception as e:  # no openssl: the hub still works, only remote browser nodes don't
            logger.error(f"No HTTPS certificate ({e}); remote nodes disabled")
            return
        self.node_server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=int(port), ssl_certfile=cert,
                                                         ssl_keyfile=key, log_level="warning", access_log=False))
        self.node_thread = threading.Thread(target=self.node_server.run, name="uvicorn-nodes", daemon=True)
        self.node_thread.start()
        url = f"https://{lan_ip()}:{port}"
        logger.warning(f"Remote nodes: open {url}/node on a phone (pairing code on the dashboard Devices page)")
        if network.get("announce", True):
            threading.Thread(target=announce, args=(url, self.device_id.split(":")[0], self._announce_stop),
                             name="announce", daemon=True).start()

    def setup(self) -> None:
        import uvicorn

        cfg = self.config.get("dashboard", {})
        host = cfg.get("host", "0.0.0.0")
        if not (cfg.get("user") and cfg.get("password")):
            host = "127.0.0.1"
            logger.warning("DASHBOARD_USER / DASHBOARD_PASS not set: dashboard only on http://127.0.0.1 (set them "
                           "in .env to open it from the local network)")
        try:
            from core.identity import registry_from_config

            self.state.registry = registry_from_config(self.config.get("identity", {}), publish=self.publish)
        except Exception as e:  # the rest of the dashboard works without it
            logger.error(f"Identity registry unavailable: {e}")
        try:
            from core.devices import DeviceRegistry

            network = self.config.get("network", {})
            self.state.devices = DeviceRegistry(network.get("devices_path", "data/devices.db"), network.get("node_id"),
                                                publish=self.publish)
        except Exception as e:
            logger.error(f"Device registry unavailable: {e}")
        try:
            from core.locations import LocationRegistry
            from modules.notify.service import NotificationService

            network = self.config.get("network", {})
            self.state.locations = LocationRegistry(network.get("devices_path", "data/devices.db"),
                                                    publish=self.publish)
            self.state.notifications = NotificationService.from_config(
                {**self.config.get("locations", {}), "telegram_bot_token": None})  # sending is the locations module's
        except Exception as e:
            logger.error(f"Locations / notifications unavailable: {e}")
        self.state.publish = self.publish
        self.state.node_hub.publish = self.publish
        app = create_app(self.state, self.config)
        self.start_node_server(app)
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=int(cfg.get("port", 8000)),
                                                    log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, name="uvicorn", daemon=True)
        self.thread.start()
        logger.warning(f"Dashboard on http://{host}:{cfg.get('port', 8000)}")

    def handle_control(self, message: Any) -> None:
        if isinstance(message, str) and message.startswith("{"):
            self.state.on_event(message)
        else:
            super().handle_control(message)

    def step(self) -> None:
        if self.thread is not None and not self.thread.is_alive():
            logger.error("Dashboard web server stopped unexpectedly")
            self.running = False  # the orchestrator restarts the module
        time.sleep(0.05)

    def teardown(self) -> None:
        self._announce_stop.set()
        if self.node_server is not None:
            self.node_server.should_exit = True
        if self.node_thread is not None:
            self.node_thread.join(timeout=5)
        if self.server is not None:
            self.server.should_exit = True
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.state.registry is not None:
            self.state.registry.close()
        if self.state.devices is not None:
            self.state.devices.close()
        for resource in (self.state.locations, self.state.notifications):
            if resource is not None:
                resource.close()


def run(event_queue, control_queue, config):
    """Module entry point for the orchestrator (own process; all events + heartbeats forwarded)."""
    DashboardModule(event_queue, control_queue, config).run()
