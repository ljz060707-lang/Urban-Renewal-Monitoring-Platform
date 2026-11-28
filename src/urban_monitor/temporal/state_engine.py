from __future__ import annotations

from dataclasses import asdict
from datetime import date
from itertools import groupby
from math import isfinite
from pathlib import Path
from typing import Iterable

import yaml

from .schemas import QualityState, StateSegment, TemporalObservation, TemporalState, TemporalTrackResult
from .transitions import derive_transition


class TemporalStateEngine:
    def __init__(self, config: dict):
        self.config = config
        self.threshold = float(config.get("probability_threshold", 0.55))
        self.allowed_presence = {QualityState(value) for value in config.get("quality_states_allowed_for_presence", ["usable", "unknown_quality"])}
        self.allowed_absence = {QualityState(value) for value in config.get("quality_states_allowed_for_absence", ["usable"])}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TemporalStateEngine":
        return cls(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    def _visual_state(self, observation: TemporalObservation) -> str | None:
        if observation.quality not in self.allowed_presence:
            return None
        scores = {
            "vacant_land": observation.vacant_probability,
            "construction_site": observation.construction_probability,
            "building": observation.building_probability,
        }
        available = {key: float(value) for key, value in scores.items() if value is not None}
        if not available:
            return None
        if any(not isfinite(value) or not 0 <= value <= 1 for value in available.values()):
            raise ValueError("Surface probabilities must be finite and in [0, 1]")
        state, value = max(available.items(), key=lambda item: item[1])
        if sum(score == value for score in available.values()) != 1:
            return None
        # A low building score alone is not evidence of absence. Even an
        # explicit vacant/construction observation requires absence quality.
        if state != "building" and observation.quality not in self.allowed_absence:
            return None
        return state if value >= self.threshold else None

    def _evidence(self, observations: list[TemporalObservation]):
        epochs = []
        notes = []
        for day, rows in groupby(sorted(observations, key=lambda item: item.date), key=lambda item: item.date):
            rows = list(rows)
            if len(rows) > 1 and "DUPLICATE_EPOCH" not in notes:
                notes.append("DUPLICATE_EPOCH")
            states = {state for row in rows if (state := self._visual_state(row)) is not None}
            if len(states) > 1:
                notes.append(f"CONFLICTING_EPOCH:{day.isoformat()}")
            epochs.append((day, next(iter(states)) if len(states) == 1 else None))
        segments: list[StateSegment] = []
        links = set()
        previous_day = None
        previous_state = None
        max_gap = int(self.config.get("max_gap_days", 550))
        for day, state in epochs:
            if state is None:
                previous_day, previous_state = day, None
                continue
            continuous = previous_state is not None and (day - previous_day).days <= max_gap
            if segments and segments[-1].state == state and continuous:
                previous = segments[-1]
                segments[-1] = StateSegment(state, previous.start_date, day, previous.observation_count + 1)
            else:
                if segments and continuous:
                    links.add((len(segments) - 1, len(segments)))
                segments.append(StateSegment(state, day, day, 1))
            previous_day, previous_state = day, state
        return epochs, segments, links, notes

    def _segments(self, observations: list[TemporalObservation]) -> list[StateSegment]:
        return self._evidence(observations)[1]

    def _confirmed(self, segment: StateSegment) -> bool:
        required = int(self.config.get("min_consecutive_observations", 2))
        if segment.state == "building":
            required = max(required, int(self.config.get("min_stable_building_observations", 2)))
        elif segment.state == "vacant_land":
            required = max(required, int(self.config.get("min_stable_vacant_observations", 2)))
        return segment.observation_count >= required and (segment.end_date - segment.start_date).days >= int(self.config.get("min_elapsed_days", 180))

    def infer(self, track_id: str, observations: Iterable[TemporalObservation]) -> TemporalTrackResult:
        epochs, segments, links, notes = self._evidence(list(observations))
        if not segments:
            return TemporalTrackResult(track_id, TemporalState.UNCERTAIN, 0.0, 0, notes=notes + ["No usable surface-state observations"])
        min_count = int(self.config.get("min_consecutive_observations", 2))
        events = []
        latest_event = None
        for i, (before, after) in enumerate(zip(segments, segments[1:])):
            if (i, i + 1) not in links or not self._confirmed(before) or not self._confirmed(after):
                continue
            event = derive_transition(before.state, after.state)
            if event != "uncertain_transition":
                events.append({"event": event, "from": before.state, "to": after.state, "date": after.start_date.isoformat(),
                    "last_before_date": before.end_date.isoformat(), "first_after_date": after.start_date.isoformat(),
                    "confirmed_at": after.end_date.isoformat()})
                if i + 1 == len(segments) - 1:
                    latest_event = event
        last = segments[-1]
        usable = sum(state is not None for _, state in epochs)
        if epochs[-1][1] is None:
            return TemporalTrackResult(track_id, TemporalState.UNCERTAIN, 0.0, usable, segments, events,
                notes + ["LATEST_OBSERVATION_UNUSABLE"])
        stable = self._confirmed(last)
        state = TemporalState.UNCERTAIN
        previous_building = len(segments) >= 2 and segments[-2].state == "building" and (len(segments) - 2, len(segments) - 1) in links
        if last.state == "building" and stable:
            state = TemporalState.NEWLY_COMPLETED_BUILDING if latest_event in {"completion", "newly_completed_building"} else TemporalState.STABLE_BUILDING
        elif last.state == "vacant_land":
            if latest_event == "demolition":
                state = TemporalState.DEMOLISHED
            elif previous_building:
                state = TemporalState.DEMOLITION_CANDIDATE
            elif stable:
                state = TemporalState.STABLE_VACANT
        elif last.state == "construction_site":
            state = TemporalState.CONSTRUCTION_ACTIVE if stable else TemporalState.CONSTRUCTION_CANDIDATE
        if latest_event == "redevelopment_start":
            state = TemporalState.REDEVELOPMENT_CANDIDATE
        if not stable:
            notes.append("TEMPORAL_INSUFFICIENT")
        confidence = min(1.0, last.observation_count / max(1, min_count + 1))
        return TemporalTrackResult(track_id, state, confidence, usable, segments, events, notes)

    def as_dict(self, result: TemporalTrackResult) -> dict:
        payload = asdict(result)
        payload["state"] = result.state.value
        return payload
