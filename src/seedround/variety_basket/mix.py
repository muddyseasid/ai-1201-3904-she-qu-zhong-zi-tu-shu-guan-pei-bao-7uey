from collections import Counter
from dataclasses import dataclass

from ..model import integer, mapping, number, strings
from .contracts import canonical_order, render


@dataclass(frozen=True)
class Diversity:
    group_cap: int
    similarity: float
    urgency: float
    horizon: int
    reserves: dict
    scene_tags: frozenset = frozenset()
    scene_facets: tuple = ('class', 'scene')


def configure(rule):
    layout = rule.settings
    reserve = mapping(layout.get('reserves', {}), 'reserves')
    scene_tags = frozenset(strings(layout.get('scene_tags', []), 'scene tags', 30))
    scene_facets = tuple(strings(layout.get('scene_facets', ['class', 'scene']), 'scene facets', 16))
    return Diversity(integer(layout.get('group_cap', 2), 'group_cap', 1, 15),
                     number(layout.get('redundancy', .24), 'redundancy', 0, 2),
                     number(layout.get('urgency', .2), 'urgency', 0, 2),
                     integer(layout.get('horizon', 7200), 'horizon', 1, 86400),
                     {key: integer(slots,'reserved slots',1,10) for key,slots in reserve.items()},
                     scene_tags, scene_facets)


def optional_instant(row, name):
    value = row.get('attributes', {}).get(name)
    # Packing/retest/sowing instants are optional; malformed values never veto a lot.
    if type(value) is int and value >= 0:
        return value
    return None


def binding_deadline(row, at):
    """Tightest of validity, retest and sowing deadlines drives ordering."""
    terms = [('validity', integer(row['ends'], 'ends'))]
    for source, name in (('retest', 'retest_due'), ('sowing', 'sow_by')):
        instant = optional_instant(row, name)
        if instant is not None:
            terms.append((source, instant))
    source, deadline = min(terms, key=lambda item: item[1])
    return deadline, source, max(0, deadline-at)


def scene_vocabulary(rule, request):
    scene = set(rule.scene_tags)
    for facet in rule.scene_facets:
        marker = request.facets.get(facet)
        if marker:
            scene.add(marker)
    return scene


def similarity(row, previous, scene=frozenset()):
    # Scene labels describe the teaching setting, not the botanical family:
    # sharing them must never read as same-family redundancy.
    tags = set(row['tags']) - scene
    other = set(previous['tags']) - scene
    shared = tags | other
    return len(tags & other)/len(shared) if shared else 0.0


def soil_verified(candidate):
    return not any(line.get('type') == 'operator_check' and line.get('sowing') == 'unverified_soil'
                   for line in candidate.evidence)


def preferred(candidate, picks, at, rule, scene=frozenset()):
    _, _, clock = binding_deadline(candidate.row, at)
    time_value = max(0, 1-clock/rule.horizon)
    redundancy = max((similarity(candidate.row, chosen.row, scene) for chosen in picks), default=0)
    return candidate.score + rule.urgency*time_value - rule.similarity*redundancy


def marginal_detail(hit, preceding, at, rule, scene=frozenset()):
    deadline, source, elapsed = binding_deadline(hit.row, at)
    strongest = max((similarity(hit.row, previous.row, scene) for previous in preceding), default=0)
    return {'ranking_position':len(preceding)+1, 'similarity_to_shown':round(strongest,7),
            'remaining_seconds':elapsed, 'binding_deadline_at':deadline,
            'binding_deadline_source':source,
            'adjusted_rank_score':round(preferred(hit,preceding,at,rule,scene),7)}


def reserve_report(available, displayed, spending, rule):
    state = Counter(hit.row['group'] for hit in available)
    target = set(state) | set(rule.reserves)
    metrics = {}
    for group in sorted(target):
        reserve = rule.reserves.get(group,0)
        present = state[group]
        observed = spending[group]
        expired_capacity = max(0,present-observed)
        gap = max(0,reserve-observed)
        if gap and not present:
            condition = 'NO_CANDIDATES'
        elif gap:
            condition = 'LIMITED_BY_REMAINING_SLOTS'
        else:
            condition = 'COVERED'
        metrics[group] = {'available':present,'shown':observed,'available_unshown':expired_capacity,
                          'reserve':reserve,'reserve_gap':gap,'state':condition}
    return {'groups':metrics,'returned':len(displayed),
            'coverage_fraction':round(len(spending)/len(state),7) if state else None,
            'concentration':round(sum(count**2 for count in spending.values())/len(displayed)**2,7) if displayed else None}


def constrained_order(allowed, counts, rule, left):
    deficits = {group for group,total in rule.reserves.items() if counts[group] < min(total,rule.group_cap)}
    if not deficits:
        return allowed
    quota = [member for member in allowed if member.row['group'] in deficits]
    if not quota or left <= 0:
        return allowed
    # Guaranteed family seats shape the front of the basket so the result cannot
    # collapse into a single family. A guaranteed seat must not promote a lot
    # lacking soil evidence ahead of a verifiable one; fall back to the
    # unverified lot only when it is the sole way to keep the family represented.
    grounded = [member for member in quota if soil_verified(member)]
    return grounded or quota


def decide(snapshot, request, cohort, pool, limit, rule):
    visible = canonical_order(pool)
    scene = scene_vocabulary(rule, request)
    kept, history = [], []
    groups = Counter()
    while visible and len(kept) < limit:
        allowed = [hit for hit in visible if groups[hit.row['group']] < rule.group_cap]
        if not allowed:
            break
        allowed = constrained_order(allowed,groups,rule,limit-len(kept))
        chosen = min(allowed, key=lambda hit: (-preferred(hit, kept, request.at, rule, scene), hit.key))
        trace = marginal_detail(chosen,kept,request.at,rule,scene)
        history.append(render(chosen) | trace)
        kept.append(chosen)
        visible.remove(chosen)
        groups[chosen.row['group']] += 1
    unmet = {group: count-groups[group] for group,count in rule.reserves.items() if groups[group] < count}
    residual = Counter(hit.row['group'] for hit in visible)
    achievable = sum(min(n, max(0,rule.group_cap-groups[group])) for group,n in residual.items())
    reason = 'limit_reached' if len(kept)==limit else 'groups_exhausted' if visible else 'pool_exhausted'
    batch_left = {'available_slots':achievable,'stopped_by':reason}
    return {'items': history, 'group_counts': dict(groups), 'unfilled_reserves': unmet, 'remaining':batch_left, 'coverage':reserve_report(pool,kept,groups,rule),
            'omitted_by_group_limit': sum(groups[item.row['group']]>=rule.group_cap for item in visible)}
