"""Ridge/logistic inference and checksum-verified serving profile delivery."""
from pathlib import Path
from functools import lru_cache
from datetime import datetime,timezone
import hashlib
import json
import os
import time
from urllib.request import urlopen
import numpy as np
from analysis.fast_h2h.serve import METRICS, TEAMS, canonical_team,utc,feature_vectors,ridge_locations

ROOT=Path(__file__).resolve().parent
PUBLISHED_BUNDLE = ROOT / 'data/h2h_serving'
DEFAULT_BUNDLE = Path(os.environ.get('GINI_H2H_LOCAL_BUNDLE', str(PUBLISHED_BUNDLE)))
PUBLISHED_REFS = {'main', 'codex/gini-predictor-preview'}
PUBLISHED_FILES = {'manifest.json': 64_000, 'profiles.json': 2_000_000, 'schedule.json': 256_000}


def signature(path):
    p=Path(path)
    return str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size


@lru_cache(maxsize=64)
def _file_hash(sig):return hashlib.sha256(Path(sig[0]).read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def _load(path,sigs):
    start=time.perf_counter();p=Path(path)
    manifest=json.loads((p/'manifest.json').read_text())
    if manifest['version']!='fast-ridge-logistic-2026-v1' or manifest['training_max_season']!=2025:
        raise ValueError('Unsupported fast prediction bundle')
    for name,sha in manifest['sha256'].items():
        if _file_hash(signature(p/name))!=sha:raise ValueError(f'Serving bundle checksum mismatch: {name}')
    model=json.loads((p/'model.json').read_text());profiles=json.loads((p/'profiles.json').read_text())
    schedule=json.loads((p/'schedule.json').read_text())
    _validate_profiles(manifest, profiles)
    return manifest,model,profiles,schedule,(time.perf_counter()-start)*1000


def _validate_profiles(manifest, profiles):
    if manifest.get('publication') == 'weekly_refresh_v1':
        for interval in manifest['profile_calendar']:
            season, week = interval['season'], interval['week']
            available, end = interval['available_at'], interval['valid_until']
            if utc(available) >= utc(end):
                raise ValueError('Invalid published profile window')
            for team in TEAMS:
                profile = profiles.get(f'{season}:{week}:{team}', {})
                if (profile.get('team'), profile.get('season'), profile.get('week'),
                    profile.get('available_at'), profile.get('valid_until')) != (team, season, week, available, end):
                    raise ValueError(f'Incomplete published Week {week} profiles')
                if utc(profile['source_max_available_at']) > utc(available) or not np.isfinite(
                    [profile.get(metric, np.nan) for metric in METRICS]).all():
                    raise ValueError(f'Invalid published Week {week} profile')


def load_bundle(bundle=DEFAULT_BUNDLE):
    p=Path(bundle).resolve()
    return _load(str(p),tuple(signature(p/n) for n in ['manifest.json','model.json','profiles.json','schedule.json','feature_definitions.json']))


def _published_bytes(ref, name):
    url = f'https://raw.githubusercontent.com/congini/gini-site/refs/heads/{ref}/data/h2h_serving/{name}'
    limit = PUBLISHED_FILES[name]
    with urlopen(url, timeout=1.5) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'Published {name} exceeds its expected size.')
    return data


def load_published_profiles(ref, local):
    """Read a newer GitHub snapshot and reuse the already verified local model."""
    if ref not in PUBLISHED_REFS:
        raise ValueError('Unsupported Head-to-Head release branch.')
    local_manifest, model, _, _, _ = local
    start = time.perf_counter()
    manifest = json.loads(_published_bytes(ref, 'manifest.json'))
    created_at = utc(manifest['created_at'])
    if created_at <= utc(local_manifest['created_at']):
        return local
    if (
        created_at > datetime.now(timezone.utc)
        or manifest['publication'] != 'weekly_refresh_v1'
        or manifest['source_hashes']
        or any(manifest[key] != local_manifest[key] for key in (
            'version', 'training_max_season', 'trained_through_available_at', 'serving_season'
        ))
        or any(manifest['sha256'][name] != local_manifest['sha256'][name] for name in (
            'model.json', 'feature_definitions.json'
        ))
    ):
        raise ValueError('The published snapshot does not match this serving model.')
    payloads = {}
    for name in ('profiles.json', 'schedule.json'):
        raw = _published_bytes(ref, name)
        if hashlib.sha256(raw).hexdigest() != manifest['sha256'][name]:
            raise ValueError(f'Published snapshot checksum mismatch for {name}.')
        payloads[name] = json.loads(raw)
    profiles, schedule = payloads['profiles.json'], payloads['schedule.json']
    if not isinstance(profiles, dict) or not isinstance(schedule, list):
        raise ValueError('The published profile files have an invalid format.')
    _validate_profiles(manifest, profiles)
    return manifest, model, profiles, schedule, (time.perf_counter() - start) * 1000


def verify_freshness(manifest,root=ROOT):
    for name,expected in manifest['source_hashes'].items():
        p=Path(root)/name
        if not p.exists() or _file_hash(signature(p))!=expected:
            raise ValueError('Saved profiles no longer match the source refresh. Run the offline fast-profile refresh before predicting.')


def predict_matchup(team_a,team_b,*,home_team,week,season=2026,as_of=None,kickoff=None,
                    replay=False,bundle=DEFAULT_BUNDLE,manual_a=0.,manual_b=0.,prepared_bundle=None):
    start=time.perf_counter()
    manifest,model,profiles,_,loading=load_bundle(bundle) if prepared_bundle is None else prepared_bundle
    verify_freshness(manifest)
    now=datetime.now(timezone.utc);as_of=utc(as_of) if as_of else now
    if as_of>now:raise ValueError('Prediction cutoff cannot be in the future')
    if season!=2026 or as_of<utc(manifest['trained_through_available_at']):
        raise ValueError('This current bundle is valid only after its training cutoff in the 2026 season')
    ta,tb=canonical_team(team_a),canonical_team(team_b)
    home=None if home_team is None else canonical_team(home_team)
    if ta==tb or home not in (None,ta,tb):raise ValueError('Invalid teams or venue')
    if kickoff and as_of>=utc(kickoff):raise ValueError('The requested cutoff is not before kickoff')
    lookup_start=time.perf_counter()
    try:a,b=profiles[f'{season}:{week}:{ta}'],profiles[f'{season}:{week}:{tb}']
    except KeyError as exc:raise ValueError('Current pregame profiles are unavailable for that week. Offline refresh required.') from exc
    for p in [a,b]:
        if p['team'] not in [ta,tb] or not utc(p['available_at'])<=as_of<utc(p['valid_until']):
            raise ValueError('Pregame profile is stale or not yet available for this cutoff')
        if utc(p['source_max_available_at'])>utc(p['available_at']):raise ValueError('Profile historical cutoff violation')
        if not replay and not utc(p['available_at'])<=now<utc(p['valid_until']):
            raise ValueError('Selected week is historical; use an explicitly labeled pregame replay')
    lookup_ms=(time.perf_counter()-lookup_start)*1000
    reverse=home==tb
    mx,tx=feature_vectors(b if reverse else a,a if reverse else b,home is None)
    points=ridge_locations(model,mx,tx)
    if reverse:points=points[::-1]
    if not np.isfinite([manual_a,manual_b]).all():raise ValueError('Invalid manual point adjustment')
    points=np.maximum(0,points+[manual_a,manual_b])
    margin=float(points[0]-points[1]);total=float(points.sum())
    ph=float(1/(1+np.exp(-model['baseline']['logistic_margin_coefficient']*margin)))
    tie=float(model['baseline']['tie_probability'])
    return dict(team_a=ta,team_b=tb,home_team=home,season=season,week=int(week),as_of=as_of.isoformat(),
        replay=bool(replay),scenario=bool(manual_a or manual_b),expected_scores={ta:float(points[0]),tb:float(points[1])},
        win_probabilities={ta:(1-tie)*ph,tb:(1-tie)*(1-ph)},tie_probability=tie,
        decisive_probabilities={ta:ph,tb:1-ph},margin_team_a=margin,spread_team_a=-margin,total=total,
        profile_cutoff=a['available_at'],profile_valid_until=a['valid_until'],version=manifest['version'],
        timings=dict(profile_lookup_ms=lookup_ms,calculation_ms=(time.perf_counter()-lookup_start)*1000-lookup_ms,
            bundle_cold_load_ms=loading,request_ms=(time.perf_counter()-start)*1000))
