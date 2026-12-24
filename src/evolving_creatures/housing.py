"""How organs share the room inside the segments that carry them.

They lie one after the other along the bone, and each takes the length its volume needs: a
thin segment is soon full, a thick one is heavy to move.
"""

from dataclasses import replace

import numpy as np

from .genome import Genome, InvalidGenome, Organ, Segment

SPARE = 1.02  # a segment that swells to house an organ keeps a little room
TOLERANCE = 1e-3  # share of a segment


def tenants(genome: Genome, segment: str) -> list[Organ]:
    """Organs that take room in a segment, from its start to its end."""
    found = [o for o in genome.organs if o.volume and o.on.segment == segment]
    return sorted(found, key=lambda o: (o.on.at, o.inside))


def slices(housed: list[Organ]) -> list[list[Organ]]:
    """Organs grouped by slice: a pair of eyes side by side shares the same one."""
    found: list[list[Organ]] = []
    for organ in housed:
        beside = found and not organ.inside and not found[-1][0].inside
        if beside and organ.on.at - found[-1][0].on.at < TOLERANCE:
            found[-1].append(organ)
        else:
            found.append([organ])
    return found


def check_room(genome: Genome) -> None:
    for segment in genome.segments:
        filled = 0.0
        for group in slices(tenants(genome, segment.id)):
            half, at = sum(segment.share(o) for o in group) / 2, group[0].on.at
            if at - half < filled - TOLERANCE or at + half > 1 + TOLERANCE:
                raise InvalidGenome(f"{genome.id}: {group[0].id} has no room in {segment.id}")
            filled = at + half


def settle(before: Genome, after: Genome, thickest: float) -> Genome:
    """Swell the segments that gained organs if they must, then push organs apart."""
    segments, places = [], {}
    for segment in after.segments:
        housed = tenants(after, segment.id)
        gained = {o.id for o in housed} - {o.id for o in tenants(before, segment.id)}
        needed = sum(segment.share(o) for o in housed)
        if gained and needed > 1:
            segment = replace(segment, radius=round(segment.radius * (SPARE * needed) ** 0.5, 4))
        if segment.radius > thickest or sum(segment.share(o) for o in housed) > 1:
            raise InvalidGenome(f"{after.id}: too many organs in {segment.id}")
        segments.append(segment)
        places |= _spread(segment, housed)
    organs = [
        replace(o, on=replace(o.on, at=places[o.id])) if o.id in places else o for o in after.organs
    ]
    return replace(after, segments=tuple(segments), organs=tuple(organs))


def _spread(segment: Segment, housed: list[Organ]) -> dict[str, float]:
    """New places for organs that overlap, as close as possible to the old ones."""
    if not housed:
        return {}
    groups = slices(housed)
    shares = np.array([sum(segment.share(o) for o in group) for group in groups])
    wanted = np.array([group[0].on.at for group in groups])
    before = shares.cumsum() - shares / 2  # where each would be if all were pushed to the start
    # What is left is the gap in front of each organ, which can only grow along the segment.
    blocks: list[list[float]] = []
    for gap in wanted - before:
        blocks.append([gap])
        while len(blocks) > 1 and np.mean(blocks[-2]) > np.mean(blocks[-1]):
            blocks[-2:] = [blocks[-2] + blocks[-1]]
    gaps = np.concatenate([np.full(len(b), np.mean(b)) for b in blocks])
    placed = gaps.clip(0, 1 - shares.sum()) + before
    return {
        organ.id: round(float(at), 4)
        for group, at in zip(groups, placed, strict=True)
        for organ in group
        if abs(at - organ.on.at) > TOLERANCE / 2
    }
