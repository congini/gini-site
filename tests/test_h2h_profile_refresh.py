"""Offline publication and fail-closed serving checks, without live downloads."""
import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import fast_matchup_serving as serving
from fast_matchup_serving import PUBLISHED_BUNDLE, load_bundle
from h2h_profile_refresh import publish_profiles


@pytest.fixture
def release(tmp_path):
    return shutil.copytree(PUBLISHED_BUNDLE, tmp_path / "serving")


def test_missing_team_fails_even_when_checksum_is_valid(release):
    path = release / "profiles.json"
    profiles = json.loads(path.read_bytes())
    del profiles["2026:12:DEN"]
    path.write_bytes(json.dumps(profiles).encode())
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["sha256"]["profiles.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_bytes(json.dumps(manifest).encode())
    with pytest.raises(ValueError, match="Incomplete published Week 12 profiles"):
        load_bundle(release)


def test_incomplete_prefix_leaves_last_release_untouched(release):
    schedule = pd.read_json(release / "schedule.json")
    schedule["game_type"] = "REG"
    schedule["home_score"] = None
    schedule["away_score"] = None
    pbp = pd.DataFrame(columns=["season", "season_type", "game_id"])
    before = {p.name: p.read_bytes() for p in release.iterdir()}
    offline_time = datetime(2026, 12, 1, 11, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="missing final score"):
        publish_profiles(pbp, schedule, 2026, bundle=release, now=offline_time)
    assert {p.name: p.read_bytes() for p in release.iterdir()} == before


def test_other_season_requires_a_new_approved_anchor(release):
    result = publish_profiles(None, None, 2027, bundle=release)
    assert result["status"] == "unsupported season"


def test_new_snapshot_reuses_packaged_model_and_validates_downloads(release, monkeypatch):
    actual = load_bundle(release)
    manifest, model, profiles, schedule, _ = actual
    week = max(row["week"] for row in manifest["profile_calendar"])
    old_manifest = dict(
        manifest,
        created_at=(serving.utc(manifest["created_at"]) - timedelta(days=1)).isoformat(),
        profile_calendar=[row for row in manifest["profile_calendar"] if row["week"] != week],
    )
    old_profiles = {key: row for key, row in profiles.items() if row["week"] != week}
    installed = (old_manifest, model, old_profiles, schedule, 0.)
    requested = []

    def download(ref, name):
        requested.append((ref, name))
        return (release / name).read_bytes()

    monkeypatch.setattr(serving, "_published_bytes", download)
    updated = serving.load_published_profiles("codex/gini-predictor-preview", installed)
    assert updated[:4] == actual[:4]
    assert updated[1] is model
    assert [name for _, name in requested] == ["manifest.json", "profiles.json", "schedule.json"]
    requested.clear()
    assert serving.load_published_profiles("main", updated) is updated
    assert requested == [("main", "manifest.json")]
    (release / "profiles.json").write_text('{}', encoding="utf-8")
    with pytest.raises(ValueError, match="Published snapshot checksum mismatch"):
        serving.load_published_profiles("codex/gini-predictor-preview", installed)


def test_sync_does_not_replace_model_with_incompatible_snapshot(release, monkeypatch):
    local = load_bundle(release)
    manifest = dict(local[0], created_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat())
    manifest["sha256"] = dict(manifest["sha256"], **{"model.json": "different"})
    monkeypatch.setattr(serving, "_published_bytes", lambda ref, name: json.dumps(manifest).encode())
    with pytest.raises(ValueError, match="does not match this serving model"):
        serving.load_published_profiles("main", local)


def test_unassigned_future_kickoff_does_not_block_current_week(release):
    schedule = pd.read_json(release / "schedule.json")
    schedule["game_type"] = "REG"
    schedule.loc[schedule.week.eq(18), "gametime"] = None
    offline_time = datetime(2026, 11, 30, 11, tzinfo=timezone.utc)
    result = publish_profiles(None, schedule, 2026, bundle=release,
                              now=datetime(2026, 11, 25, 11, tzinfo=timezone.utc))
    assert result == {"status": "already published", "week": 12}
    schedule.loc[schedule.week.eq(13), "gametime"] = None
    with pytest.raises(ValueError, match="Week 13 opening kickoff time is unverified"):
        publish_profiles(None, schedule, 2026, bundle=release, now=offline_time)
