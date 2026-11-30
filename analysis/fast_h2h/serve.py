"""Prediction-only serving: stdlib + NumPy. Never imports training or pandas.

All scores are FINAL-game scores, inclusive of historical regular-season OT.
The API's team_a/team_b order is retained in every returned field.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE / 'bundle_v1'
METRICS = (
    'pregame_elo', 'points_scored_recent', 'points_allowed_recent',
    'points_scored_season', 'points_allowed_season', 'current_games',
    'recent_games', 'prior_games', 'turnover_rate_recent', 'turnover_rate_season',
    'takeaway_rate_recent', 'takeaway_rate_season', 'turnovers_per_game_recent',
    'turnovers_per_game_season', 'takeaways_per_game_recent',
    'takeaways_per_game_season', 'opponent_pregame_elo_recent',
    'opponent_pregame_elo_season')
ALIASES = {'ARZ':'ARI', 'BLT':'BAL', 'CLV':'CLE', 'JAC':'JAX', 'LAR':'LA',
           'STL':'LA', 'SD':'LAC', 'OAK':'LV', 'WSH':'WAS'}
TEAMS = frozenset('ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split())


def canonical_team(team):
    name = ALIASES.get(str(team).strip().upper(), str(team).strip().upper())
    if name not in TEAMS:
        raise ValueError(f'Unknown NFL team: {team}')
    return name


def utc(value):
    dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Timestamps require an explicit timezone')
    return dt.astimezone(timezone.utc)


def feature_vectors(home_profile, away_profile, neutral=False):
    """Only the explicit allowlist can enter the fitted model."""
    for profile in (home_profile,away_profile):
        missing=set(METRICS)-profile.keys()
        if missing:raise ValueError('Missing approved pregame features: '+', '.join(sorted(missing)))
    h = np.array([home_profile[k] for k in METRICS], dtype=float)
    a = np.array([away_profile[k] for k in METRICS], dtype=float)
    if not np.isfinite(h).all() or not np.isfinite(a).all():
        raise ValueError('Missing/nonfinite approved pregame features')
    return np.r_[h-a, 0. if neutral else 1.], np.r_[(h+a)/2, abs(h[0]-a[0]), float(neutral)]


def ridge_locations(model, margin_x, total_x):
    # Mirrored no-intercept Ridge cancels the scaler centering term exactly.
    margin = float(np.dot(margin_x, np.array(model['margin']['coef']) / model['margin']['scale']))
    t = model['total']
    total = float(np.dot((total_x-np.array(t['mean'])) / t['scale'], t['coef']) + t['intercept'])
    total = max(total, abs(margin))
    return np.array([(total+margin)/2, (total-margin)/2])


def joint_distribution(locations, uncertainty, tie_weight=None):
    """A normalized discrete bivariate Gaussian law, not independent scores.

    Conditioning on nonnegative integers removes invalid negative scores.
    A diagonal weight estimated from final-game labels accounts for OT ties.
    The numerical upper boundary extends, rather than dropping material mass.
    """
    center = np.asarray(locations, float) + np.asarray(uncertainty['mean'], float)
    cov = np.asarray(uncertainty['covariance'], float) * float(uncertainty['scale'])**2
    if center.shape != (2,) or cov.shape != (2,2) or not np.isfinite(center).all():
        raise ValueError('Invalid score location/covariance')
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError('Score covariance must be positive definite')
    inv = np.linalg.inv(cov)
    limits = np.maximum(32, np.ceil(center + 10*np.sqrt(np.diag(cov))).astype(int))
    weight = float(uncertainty['tie_weight'] if tie_weight is None else tie_weight)
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError('Tie weight must be positive')
    for _ in range(8):
        h, a = np.arange(limits[0]+1), np.arange(limits[1]+1)
        x, y = h[:,None]-center[0], a[None,:]-center[1]
        logp = -.5*(inv[0,0]*x*x + 2*inv[0,1]*x*y + inv[1,1]*y*y)
        diag = np.arange(min(len(h),len(a)))
        logp[diag,diag] += np.log(weight)
        p = np.exp(logp-logp.max()); p /= p.sum()
        edge = float(p[-1,:].sum()+p[:,-1].sum()-p[-1,-1])
        if edge <= 1e-12:
            return h, a, p
        limits += np.ceil(3*np.sqrt(np.diag(cov))).astype(int)
    raise ValueError('Numerical score support could not be bounded safely')


def quantiles(values, probs, levels=(.05,.5,.95)):
    return [float(values[min(np.searchsorted(np.cumsum(probs), q), len(values)-1)]) for q in levels]


def summarize(h, a, p):
    hp, ap = p.sum(axis=1), p.sum(axis=0)
    eh, ea = float(h@hp), float(a@ap)
    diff = h[:,None]-a[None,:]
    win, lose, tie = float(p[diff>0].sum()), float(p[diff<0].sum()), float(p[diff==0].sum())
    margins = np.arange(-int(a[-1]), int(h[-1])+1)
    mp = np.bincount((diff+a[-1]).ravel(), weights=p.ravel(), minlength=len(margins))
    totals = np.arange(int(h[-1]+a[-1])+1)
    tp = np.bincount((h[:,None]+a[None,:]).ravel(), weights=p.ravel(), minlength=len(totals))
    return dict(expected_home=eh, expected_away=ea, margin=eh-ea, total=eh+ea,
                home_win_probability=win, away_win_probability=lose, tie_probability=tie,
                home_interval_90=quantiles(h,hp)[::2], away_interval_90=quantiles(a,ap)[::2],
                margin_interval_90=quantiles(margins,mp)[::2], total_interval_90=quantiles(totals,tp)[::2])


@lru_cache(maxsize=4)
def _load_bundle(directory, signature):
    path = Path(directory)
    manifest = json.loads((path/'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Bundle checksum mismatch: {name}')
    if manifest['training_max_season'] != 2022 or manifest['version'] != 'fast-h2h-v1':
        raise ValueError('Unsupported bundle training/version contract')
    model = json.loads((path/'model.json').read_text())
    profiles = json.loads((path/'profiles.json').read_text())
    if any(p['season'] != 2023 for p in profiles.values()):
        raise ValueError('Only the exported 2023 historical serving environment is supported')
    return manifest, model, profiles


def load_bundle(directory=DEFAULT_BUNDLE):
    path = Path(directory).resolve()
    # Versioned bundles are immutable. Include file stat signatures to refresh
    # cache automatically after an explicit artifact/profile replacement.
    sig = tuple((name,(path/name).stat().st_mtime_ns,(path/name).stat().st_size)
                for name in ('manifest.json','model.json','profiles.json'))
    return _load_bundle(str(path),sig)


def lookup_profile(profiles, season, week, team):
    try:
        return profiles[f'{season}:{week}:{canonical_team(team)}']
    except KeyError as exc:
        raise ValueError('No exported as-of team profile: offline refresh required (including bye weeks)') from exc


def validate_context(manifest, profiles, *, season, week, as_of, kickoff):
    as_of, kickoff = utc(as_of), utc(kickoff)
    if not utc(manifest['trained_through_available_at']) <= as_of < kickoff:
        raise ValueError('Request predates fitted model availability or is not pre-kickoff')
    if season != 2023 or not 1 <= week <= 18:
        raise ValueError('This bundle supports historical 2023 regular-season profiles only; never 2024/2026')
    for profile in profiles:
        if profile['season'] != season or profile['week'] != week:
            raise ValueError('Profile season/week mismatch')
        if not utc(profile['available_at']) <= as_of < utc(profile['valid_until']) or kickoff >= utc(profile['valid_until']):
            raise ValueError('Stale or future pregame profile')
        if utc(profile['source_max_available_at']) > utc(profile['available_at']):
            raise ValueError('Historical feature cutoff violation')


def predict_from_profiles(team_a, team_b, profile_a, profile_b, *, home_team,
                          season, week, as_of, kickoff, bundle=DEFAULT_BUNDLE):
    start = time.perf_counter()
    ta, tb = canonical_team(team_a), canonical_team(team_b)
    if ta == tb:
        raise ValueError('Select two different teams')
    home = None if home_team is None else canonical_team(home_team)
    if home not in (None,ta,tb):
        raise ValueError('Home team must be one of the selected teams or None for neutral')
    manifest, model, _ = load_bundle(bundle)
    if canonical_team(profile_a['team']) != ta or canonical_team(profile_b['team']) != tb:
        raise ValueError('Team/profile mismatch')
    validate_context(manifest,[profile_a,profile_b],season=season,week=week,as_of=as_of,kickoff=kickoff)
    reverse = home == tb
    ph, pa = (profile_b,profile_a) if reverse else (profile_a,profile_b)
    mx, tx = feature_vectors(ph,pa,neutral=home is None)
    loc = ridge_locations(model,mx,tx)
    grid = joint_distribution(loc,model['uncertainty'])
    result = summarize(*grid)
    ea, eb = (result['expected_away'],result['expected_home']) if reverse else (result['expected_home'],result['expected_away'])
    wa, wb = (result['away_win_probability'],result['home_win_probability']) if reverse else (result['home_win_probability'],result['away_win_probability'])
    ia, ib = (result['away_interval_90'],result['home_interval_90']) if reverse else (result['home_interval_90'],result['away_interval_90'])
    return dict(version=manifest['version'],environment='historical 2023 regular season; final scores include historical OT',
                team_a=ta,team_b=tb,home_team=home,season=season,week=week,as_of=as_of,kickoff=kickoff,
                expected_scores={ta:ea,tb:eb},display_scores={ta:int(np.floor(ea+.5)),tb:int(np.floor(eb+.5))},
                win_probabilities={ta:wa,tb:wb},tie_probability=result['tie_probability'],
                decisive_win_probabilities={ta:wa/(wa+wb),tb:wb/(wa+wb)},
                margin_team_a=ea-eb,spread_team_a=eb-ea,total=ea+eb,
                score_intervals_90={ta:ia,tb:ib},
                raw_ridge_scores={ta:float(loc[1 if reverse else 0]),tb:float(loc[0 if reverse else 1])},
                feature_cutoffs={ta:profile_a['available_at'],tb:profile_b['available_at']},
                runtime_ms=(time.perf_counter()-start)*1000)


def predict_matchup(team_a, team_b, *, home_team, season, week, as_of, kickoff, bundle=DEFAULT_BUNDLE):
    start = time.perf_counter()
    _,_,profiles = load_bundle(bundle)
    result = predict_from_profiles(team_a,team_b,lookup_profile(profiles,season,week,team_a),
                lookup_profile(profiles,season,week,team_b),home_team=home_team,season=season,week=week,
                as_of=as_of,kickoff=kickoff,bundle=bundle)
    result['runtime_ms'] = (time.perf_counter()-start)*1000
    return result


def predict_ridge_reference(team_a, team_b, *, home_team, season, week, as_of, kickoff, bundle=DEFAULT_BUNDLE):
    """Preserved simpler reference, not presented as a joint score distribution.

    This uses the SAME exported Ridge coefficients and training-only logistic
    calibration evaluated offline. No old production calibrator is accessed.
    """
    start=time.perf_counter()
    ta,tb=canonical_team(team_a),canonical_team(team_b)
    if ta==tb:raise ValueError('Select two different teams')
    home=None if home_team is None else canonical_team(home_team)
    if home not in (None,ta,tb):raise ValueError('Invalid home team')
    manifest,model,profiles=load_bundle(bundle)
    pa,pb=lookup_profile(profiles,season,week,ta),lookup_profile(profiles,season,week,tb)
    validate_context(manifest,[pa,pb],season=season,week=week,as_of=as_of,kickoff=kickoff)
    reverse=home==tb
    mx,tx=feature_vectors(pb if reverse else pa,pa if reverse else pb,home is None)
    loc=ridge_locations(model,mx,tx)
    if reverse:loc=loc[::-1]
    prob=float(1/(1+np.exp(-model['baseline']['logistic_margin_coefficient']*(loc[0]-loc[1]))))
    tie=float(model['baseline']['tie_probability'])
    return dict(version=manifest['version'],method='Ridge reference + training-only margin logistic; not a joint score law',
        team_a=ta,team_b=tb,home_team=home,season=season,week=week,
        expected_scores={ta:float(loc[0]),tb:float(loc[1])},
        win_probabilities={ta:(1-tie)*prob,tb:(1-tie)*(1-prob)},tie_probability=tie,
        decisive_win_probabilities={ta:prob,tb:1-prob},margin_team_a=float(loc[0]-loc[1]),
        spread_team_a=float(loc[1]-loc[0]),total=float(loc.sum()),runtime_ms=(time.perf_counter()-start)*1000)
