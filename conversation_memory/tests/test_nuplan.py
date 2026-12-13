"""The nuPlan converter on a synthetic log with nuPlan's tables (no real data needed).

The log: 60 s at 20 Hz. The ego drives east at 10 m/s, slows to 5 m/s from 30 s to 35 s and
speeds up again. A car drives 20 m ahead at the ego's speed, a pedestrian stands 6 m left of
the road at x = 300 m, a traffic cone sits by the road, and a truck stays 300 m away.
"""

import math
import sqlite3

import numpy as np
import pytest

from xtalk import nuplan

HZ, SECONDS = 20, 60


def _ego_x(t):
    # 10 m/s, then 5 m/s between 30 and 35 s (linear ramps of 1 s), then 10 m/s again
    xs, x, prev = [], 0.0, 0.0
    for ti in t:
        v = 10.0 if ti < 29 or ti > 36 else (5.0 if 30 <= ti <= 35 else (10 - 5 * (ti - 29) if ti < 30 else 5 + 5 * (ti - 35)))
        x += v * (ti - prev)
        prev = ti
        xs.append(x)
    return np.array(xs)


@pytest.fixture
def log_db(tmp_path):
    path = tmp_path / "2021.01.01.00.00.00_veh-00_00000_00001.db"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE log (token BLOB, vehicle_name TEXT, location TEXT, logfile TEXT);
        CREATE TABLE ego_pose (token BLOB, timestamp INTEGER, x REAL, y REAL, z REAL,
                               qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL);
        CREATE TABLE lidar_pc (token BLOB, next_token BLOB, prev_token BLOB, ego_pose_token BLOB,
                               lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE category (token BLOB, name TEXT, description TEXT);
        CREATE TABLE track (token BLOB, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE lidar_box (token BLOB, lidar_pc_token BLOB, track_token BLOB, next_token BLOB,
                                prev_token BLOB, x REAL, y REAL, z REAL, width REAL, length REAL,
                                height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
    """)
    db.execute("INSERT INTO log VALUES (?, 'veh-00', 'us-nv-las-vegas-strip', '2021.01.01.00.00.00_veh-00_00000_00001')", (b"L",))
    for name in ("vehicle", "pedestrian", "traffic_cone"):
        db.execute("INSERT INTO category VALUES (?, ?, '')", (name.encode(), name))
    tracks = {b"car": "vehicle", b"ped": "pedestrian", b"cone": "traffic_cone", b"far": "vehicle"}
    for token, cat in tracks.items():
        db.execute("INSERT INTO track VALUES (?, ?, 2, 4, 1.5)", (token, cat.encode()))
    t = np.arange(SECONDS * HZ) / HZ
    ego_x = _ego_x(t)
    yaw = 0.0  # east; quaternion of a yaw about z
    qw, qz = math.cos(yaw / 2), math.sin(yaw / 2)
    for i, (ti, x) in enumerate(zip(t, ego_x)):
        sweep, pose = f"s{i}".encode(), f"p{i}".encode()
        stamp = 1_600_000_000_000_000 + int(ti * 1e6)
        db.execute("INSERT INTO ego_pose VALUES (?, ?, ?, 0, 0, ?, 0, 0, ?, 0, 0, 0)", (pose, stamp, 1000 + x, qw, qz))
        db.execute("INSERT INTO lidar_pc VALUES (?, NULL, NULL, ?, NULL, NULL, '', ?)", (sweep, pose, stamp))
        boxes = [(b"car", 1000 + x + 20, 0.0), (b"ped", 1300.0, 6.0), (b"cone", 1000 + x + 8, -4.0),
                 (b"far", 1000 + x + 300, 0.0)]
        for track, bx, by in boxes:
            db.execute("INSERT INTO lidar_box VALUES (?, ?, ?, NULL, NULL, ?, ?, 0, 2, 4, 1.5, 0, 0, 0, 0, 1)",
                       (track + sweep, sweep, track, bx, by))
    db.commit()
    db.close()
    return path


def test_missing_tables_are_reported(tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    with pytest.raises(nuplan.NotANuPlanDB, match="table lidar_pc"):
        nuplan.connect(path)


def test_convert_makes_a_valid_long_scene(log_db, tmp_path):
    with nuplan.connect(log_db) as db:
        scene = nuplan.convert(db, start_s=5.0, duration_s=40.0, scene_id="synthetic")
    nuplan.save(scene, tmp_path / "synthetic")  # raises on any X-CPS validation problem
    assert scene["num_frames"] == 400 and scene["dt_s"] == 0.1 and scene["coordinate_frame"] == "local"
    assert len(scene["ego"]["x"]) == 420
    ids = {a["token"]: a for a in scene["agents"]}
    assert set(ids) == {b"car".hex(), b"ped".hex()}  # cone (static) and far truck dropped
    car, ped = ids[b"car".hex()], ids[b"ped".hex()]
    # ids follow closest approach: the pedestrian is passed at 6 m, the car stays 20 m ahead
    assert (ped["id"], car["id"]) == (1, 2)
    assert car["camera"] == "front_camera" and car["type"] == "vehicle"
    assert ped["camera"] == "left_camera" and ped["type"] == "pedestrian"
    vx = np.array(scene["ego"]["vx"][20:])
    assert vx[:100].mean() == pytest.approx(10.0, abs=0.1)  # 5-15 s
    assert vx.min() == pytest.approx(5.0, abs=0.1)  # the slow-down at 30-35 s
    assert abs(scene["ego"]["x"][0]) < 1.5  # origin just before the first stored frame


def test_scan_finds_the_slowdown(log_db):
    with nuplan.connect(log_db) as db:
        found = nuplan.candidates(db, duration_s=30.0, stride_s=5.0)
    assert found and found[0].slowdowns >= 1
    assert found[0].heading_change_deg < 1.0


@pytest.mark.slow
def test_x_cps_models_and_a_conversation_run_on_a_converted_scene(log_db, tmp_path, monkeypatch):
    from xcps.explain.attribution.planner_shap import AttributionConfig
    from xcps.explain.pipeline import ensure_model_outputs

    from xtalk import config
    from xtalk.evidence_cache import CachedModels
    from xtalk.offline import OfflineLLM
    from xtalk.runner import open_scene, run_conversation

    monkeypatch.setattr(config, "ROOT", tmp_path)
    with nuplan.connect(log_db) as db:
        nuplan.save(nuplan.convert(db, 5.0, 40.0, "synthetic"), tmp_path / "scenes" / "synthetic")
    models = CachedModels.load(AttributionConfig(seed=0, nsamples=64, background_size=16,
                                                 variance_top=100, sensitivity_top=30, top_k=10))
    models.cache_dir = tmp_path / "attribution"
    scene = open_scene("synthetic", models, log=lambda _m: None)
    assert (tmp_path / "outputs" / "synthetic" / "planner.json").is_file()
    conv = {"id": "syn", "scene": "synthetic", "turns": [
        {"text": "Why did the ego slow down at 31 seconds?", "asked_at": 31.5},
        {"text": "How did agent 1 influence that?", "asked_at": 33.0},
        {"text": "What is it predicted to do now?", "asked_at": 36.0},
    ]}
    rows = run_conversation(conv, "memory", scene, OfflineLLM(), models, model_key="offline")
    assert [r["status"] for r in rows] == ["ok", "ok", "ok"], [r["error"] for r in rows]
    assert (rows[1]["used_agent"], rows[1]["used_frame"]) == (1, 310)
    assert (rows[2]["used_agent"], rows[2]["used_frame"]) == (1, 360)
    del ensure_model_outputs
