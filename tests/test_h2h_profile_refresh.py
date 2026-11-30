"""Offline publication and fail-closed serving checks, without live downloads."""
import hashlib
import json
import shutil
from datetime import datetime, timezone

import pandas as pd
import pytest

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
