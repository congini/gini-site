"""Approved profile calculations shared with the offline Week 12 export."""
import numpy as np

from analysis.fast_h2h.serve import METRICS, TEAMS
from analysis.possession_features import _smooth

RATE_METRICS=['turnover_rate','takeaway_rate','turnovers_per_game','takeaways_per_game','opponent_pregame_elo']


def increment_core(seed,games,stats,week):
    """Exact approved weekly formulas, starting from the saved preseason anchor.

    Preseason Elo is already regressed. Do not regress it a second time.
    Scores/rates retain seven weeks, 3.5-week half-life and three prior equivalents.
    """
    if set(seed)!=TEAMS:raise ValueError('Complete32-team preseason anchor required')
    if any(set(METRICS)-set(p) for p in seed.values()):raise ValueError('Missing preseason core feature')
    if any(p['current_games']!=0 or p['recent_games']!=0 or not np.isfinite(list(p.values())).all() for p in seed.values()):
        raise ValueError('Anchor must be finite preseason values, not a stale current-week profile')
    g=games.loc[games.week.lt(week)].copy()
    if g[['home_score','away_score']].isna().any().any():raise ValueError('Previous week is incomplete')
    s=stats.loc[stats.game_id.isin(g.game_id)].copy()
    if s.duplicated(['game_id','team']).any() or len(s)!=2*len(g):raise ValueError('Missing or duplicate prior team statistics')
    lookup=s.set_index(['game_id','team']);ratings={t:float(seed[t]['pregame_elo']) for t in TEAMS}
    histories={t:[] for t in TEAMS}
    for w,group in g.groupby('week',sort=True):
        before=dict(ratings);updates={t:0. for t in TEAMS}
        for r in group.itertuples():
            h,a=r.home_team,r.away_team;hs,ass=float(r.home_score),float(r.away_score)
            expected=1/(1+10**(-(before[h]-before[a]+(0 if str(r.location).lower()=='neutral' else 55))/400))
            change=20*((1 if hs>ass else 0 if hs<ass else .5)-expected)
            updates[h]+=change;updates[a]-=change
            for t,opp,scored,allowed in [(h,a,hs,ass),(a,h,ass,hs)]:
                v=lookup.loc[(r.game_id,t)]
                if v['opponent']!=opp:raise ValueError('Team/opponent perspective mismatch')
                vals=[float(v[k]) for k in RATE_METRICS[:-1]]
                if not np.isfinite(vals).all():raise ValueError('Missing approved turnover/takeaway rates')
                histories[t].append(dict(week=int(w),scored=scored,allowed=allowed,
                    **dict(zip(RATE_METRICS[:-1],vals)),opponent_pregame_elo=before[opp]))
        for t in TEAMS:ratings[t]+=updates[t]
    out={}
    for t in sorted(TEAMS):
        hist=histories[t];recent=[r for r in hist if week-7<=r['week']<week]
        weights=np.array([2**(-(week-1-r['week'])/3.5) for r in recent])
        p=dict(pregame_elo=ratings[t],current_games=len(hist),recent_games=len(recent),prior_games=seed[t]['prior_games'])
        for name,col in [('scored','points_scored'),('allowed','points_allowed')]:
            p[col+'_recent']=(np.dot(weights,[r[name] for r in recent])+3*seed[t][col+'_recent'])/(weights.sum()+3)
            p[col+'_season']=(sum(r[name] for r in hist)+3*seed[t][col+'_season'])/(len(hist)+3)
        for metric in RATE_METRICS:
            p[metric+'_recent']=_smooth(recent,metric,seed[t][metric+'_recent'],weights)
            p[metric+'_season']=_smooth(hist,metric,seed[t][metric+'_season'])
        if set(p)!=set(METRICS) or not np.isfinite(list(p.values())).all():raise ValueError('Invalid current core profile')
        out[t]={k:float(p[k]) for k in METRICS}
    return out
