"""The decision tools, answered by Liquid's hosted d1 decisions API.

Ported from the former DecisionMCP server (decision_mcp/tools/video_*.py, music_*.py): each tool asks d1
fixed typed questions (choice / noul / score) about a short text state, optionally with frames or audio,
then turns the answers into the bounded output its ``_tool_shapes`` model describes. The model only ever
picks among fixed labels; numbers such as intervals and duration limits are applied in code.

Thresholds are plain cut-offs on uncalibrated probabilities: treat outputs as work-queue hints.
"""
from __future__ import annotations

import base64
import io
import wave
from typing import Any

import httpx

from .config import Settings


class D1Error(RuntimeError):
    """The API call failed or answered in an unexpected shape."""


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def ask(settings: Settings, state: dict, questions: dict, *, images: list[str] | None = None,
        audio_wav: bytes | None = None, client: httpx.Client | None = None) -> dict:
    """One ``systemone`` call; ``images`` are base64 JPEGs. Returns the raw reply."""
    if not settings.liquid_api_key:
        raise D1Error("no AUTOVID_LIQUID_API_KEY set")
    body: dict[str, Any] = {"model": settings.decision_model, "state": state, "questions": questions}
    if images:
        body["images"] = [{"content_type": "image/jpeg", "base64": b} for b in images]
    if audio_wav:
        body["audio"] = [{"content_type": "audio/wav", "base64": base64.b64encode(audio_wav).decode()}]
    url = settings.liquid_base_url.rstrip("/") + "/systemone"
    headers = {"Authorization": f"Bearer {settings.liquid_api_key}"}
    try:
        r = (client or httpx).post(url, json=body, headers=headers, timeout=60.0)
    except httpx.HTTPError as e:
        raise D1Error(f"d1 request failed: {e}") from e
    if r.status_code != 200:
        raise D1Error(f"d1 HTTP {r.status_code}: {r.text[:300]}")
    raw = r.json()
    if not isinstance(raw, dict) or not isinstance(raw.get("answers"), dict):
        raise D1Error(f"d1 reply has no answers: {str(raw)[:300]}")
    return raw


def _answer(raw: dict, key: str, kind: str) -> dict:
    entry = raw["answers"].get(key)
    if not isinstance(entry, dict) or entry.get("type") != kind or kind not in entry:
        raise D1Error(f"d1 answer {key!r} is not a {kind}: {entry!r}")
    return entry


def _choice(raw: dict, key: str, labels) -> tuple[str, float]:
    entry = _answer(raw, key, "choice")
    if entry["choice"] not in labels:
        raise D1Error(f"unexpected {key} label {entry['choice']!r}")
    return entry["choice"], float(entry.get("confidence", 0.0))


def _yes(raw: dict, key: str) -> float:
    return float(_answer(raw, key, "noul")["noul"])


def _level(raw: dict, key: str) -> tuple[int, str]:
    """Nearest legend level to d1's expected score, clamped to the legend."""
    entry = _answer(raw, key, "score")
    legend = entry.get("legend") or {}
    try:
        level = min(max(round(float(entry["score"])), 0), max(int(k) for k in legend))
        return level, str(legend[str(level)])
    except (TypeError, ValueError, KeyError) as e:
        raise D1Error(f"malformed score at {key!r}: {entry!r}") from e


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

_REGION_Q = {
    "action": {"type": "choice", "instructions": (
        "Given the sampler statistics in `region`, what should the video analyzer do with this region next?"),
        "criteria": {
            "sufficient": "the existing frames describe the region well enough; no more sampling needed",
            "densify": ("something interesting is happening but the current frames are too sparse; "
                        "sample this region more densely"),
            "inspect_more": ("a specific spot is unclear and needs a few extra frames around it, "
                             "without densifying the whole region"),
            "flag_review": "the statistics are confusing or contradictory; a human should look at this region",
        }},
    "has_content": {"type": "noul", "instructions": (
        "Does `region` look like it contains meaningful content (action, people, events, notable scene "
        "changes) rather than dead time?")},
    "ambiguity": {"type": "score", "instructions": "How ambiguous is what is happening in `region`?",
                  "criteria": ["clearly understood", "mostly clear with minor gaps", "significantly unclear",
                               "cannot tell what is happening"]},
}

_SIDES = "at most three frames shortly before/after the candidate cut"
_BOUNDARY_Q = {
    "different_scene": {"type": "choice", "instructions": (
        f"The attached frames show {_SIDES}. Do the two sides show two clearly different scenes "
        "(place, subject, or camera setup)?"),
        "criteria": {
            "same_scene": "one continuous scene: same place, subjects and lighting",
            "different_scene": "two different scenes: the place, subject, shot size or lighting changes",
            "hard_to_tell": "the frames are too similar, blurred, or too few to judge",
        }},
    "is_cut": {"type": "noul", "instructions": (
        f"Do {_SIDES} indicate a deliberate edit cut between them (an abrupt transition rather than "
        "continuous camera movement)?")},
    "cut_position": {"type": "score", "instructions": (
        "If the true cut is not exactly at the candidate, where is it relative to the candidate frame?"),
        "criteria": ["clearly before the candidate frame", "essentially at the candidate frame",
                     "clearly after the candidate frame"]},
}

_CONTINUITY_Q = {
    "relation": {"type": "choice", "instructions": (
        "`context` summarizes two adjacent windows of one video; when images are attached, the first shows "
        "the end of the left window and the second the start of the right window. Do the two windows "
        "belong to the same continuous scene?"),
        "criteria": {
            "same_scene": ("one continuous scene: same setting and subjects, the activity continues across "
                           "the boundary"),
            "different_scene": ("different scenes: the setting, subjects or activity clearly change at the "
                                "boundary"),
            "needs_verification": ("the evidence is insufficient or contradictory; the boundary should be "
                                   "inspected more closely before deciding"),
        }},
    "shared_subjects": {"type": "noul",
                        "instructions": "Do the two windows share the same main subjects and setting?"},
    "change_magnitude": {"type": "score", "instructions": "How much changes between the left and right window?",
                         "criteria": ["nothing changes: same scene continues",
                                      "subtle: minor drift within one scene",
                                      "clear: a different shot or subject, possibly the same scene",
                                      "complete: entirely different scene"]},
}

_SEGMENT_Q = {
    "verdict": {"type": "choice", "instructions": (
        "Judging `summary` together with the attached evidence frames, what should happen to this candidate "
        "clip?"),
        "criteria": {
            "accept": "the evidence supports the description; the clip is meaningful and usable in an edit",
            "needs_evidence": "possibly meaningful, but the frames or description are insufficient to be confident",
            "reject": "not meaningful: dead time, accidental recording, or nothing happens",
            "flag_review": "the evidence and description disagree, or the content needs a human decision",
        }},
    "is_highlight": {"type": "noul", "instructions": (
        "Could `summary` (with the frames) be a highlight worth keeping in a rough cut (action, emotion, "
        "key moment)?")},
    "self_contained": {"type": "noul", "instructions": (
        "Do the frames and `summary` describe a self-contained moment — the action starts and finishes "
        "inside the clip?")},
    "quality": {"type": "score", "instructions": "How good is this clip as edit material?",
                "criteria": ["poor: unusable (unreadable, shaky, empty)", "fair: usable but weak",
                             "good: solid material", "excellent: standout material"]},
}

_SEQUENCE_Q = {
    "action": {"type": "choice", "instructions": (
        "Given the drafted music-section cut plan in `plan`, what should the editor change, if anything?"),
        "criteria": {
            "approve": "the clip choices and pacing fit this section of the music",
            "replace_clip": ("the pacing works but one of the clips does not fit the music's mood here, or "
                             "repeats footage used just before it"),
            "slow_pace": ("the cuts are too frequent for the music in this section; fewer, longer shots "
                          "would fit"),
            "fast_pace": ("the cuts are too sparse for the music in this section; more frequent cuts would "
                          "fit the rhythm"),
        }},
    "concern": {"type": "choice", "instructions": "What is the main weakness of `plan`, if any?",
                "criteria": {"none": "no notable weakness",
                             "pacing": "the cutting rhythm does not match the music",
                             "repetition": "clips look or sound too similar to each other",
                             "mood_fit": "the footage mood does not match this part of the music"}},
}

_MOOD_Q = {
    "mood": {"type": "choice", "instructions": (
        "Listen to the audio clip described in `context`. What is its overall musical character?"),
        "criteria": {
            "calm": "quiet, sparse, ambient or slow; little rhythmic drive",
            "neutral": "steady background music without a strong character",
            "energetic": "clear rhythm and movement; would suit active visuals",
            "driving": "intense, loud, propulsive; demands fast cutting",
        }},
    "energy": {"type": "score", "instructions": "How much energy does the audio have?",
               "criteria": ["very low: near silence or ambient wash", "low: gentle and restrained",
                            "high: busy and assertive", "very high: loud and intense"]},
    "builds": {"type": "noul", "instructions": (
        "Does the audio build in intensity toward the end (a rise or drop about to happen)?")},
}

_LOOK_Q = {
    "look": {"type": "choice", "instructions": (
        "The attached frame is one shot of a travel vlog (`context` says what happens). Which colour look "
        "suits this shot best?"),
        "criteria": {
            "overcast": "grey, cloudy or flat daylight; the scene looks dull and needs warmth and life",
            "lush": "bright daylight on greenery, mountains, fields or sky; colours are already good",
            "golden": "sunset, sunrise, dusk or warm lamplight; warm light worth enhancing",
            "night": "dark: night, a dim room, low light, mostly shadows",
            "water": "rain, river, pool, sea or underwater; wet, blue-green tones",
            "people": "close-up of people or faces talking; skin tones matter most",
        }},
    "exposure": {"type": "score", "instructions": "How is the frame exposed?",
                 "criteria": ["too dark", "well exposed", "too bright"]},
}

DENSIFY_FACTOR = 0.5      # region: densify halves the interval
CUT_YES = 0.5             # boundary: P(cut) needed to call a verified boundary
HIGHLIGHT_ACCEPT = 0.7    # segment verdict tightening
COMPLETE_ACTION = 0.5
MOOD_SR, MOOD_MAX_S = 16000, 30


# ---------------------------------------------------------------------------
# Tools: arguments as DecisionClient sends them → output dict of the matching _tool_shapes model
# ---------------------------------------------------------------------------


def video_region(s: Settings, summary: str, current_interval_s: float, min_interval_s: float = 0.5,
                 max_interval_s: float = 30.0, client=None) -> dict:
    raw = ask(s, {"region": summary}, _REGION_Q, client=client)
    action, conf = _choice(raw, "action", _REGION_Q["action"]["criteria"])
    level, text = _level(raw, "ambiguity")
    suggested = max(min(current_interval_s * DENSIFY_FACTOR, max_interval_s), min_interval_s) \
        if action == "densify" else None
    return {"action": action, "suggested_interval_s": suggested, "has_content": _yes(raw, "has_content"),
            "ambiguity_level": level, "ambiguity_text": text, "confidence": conf, "details": raw}


def video_boundary(s: Settings, context: str, before: list[str], after: list[str], client=None) -> dict:
    raw = ask(s, {"context": context}, _BOUNDARY_Q, images=[*before, *after], client=client)
    scene, conf = _choice(raw, "different_scene", _BOUNDARY_Q["different_scene"]["criteria"])
    cut_p = _yes(raw, "is_cut")
    level, _ = _level(raw, "cut_position")
    if scene == "different_scene" and cut_p >= CUT_YES:
        verdict = "boundary"
    elif scene == "same_scene" and cut_p < CUT_YES:
        verdict = "not_boundary"
    else:
        verdict = "shift"
    return {"verdict": verdict, "position_hint": ("before", "at", "after")[level], "cut_probability": cut_p,
            "confidence": conf, "details": raw}


def video_continuity(s: Settings, context: str, images: list[str] | None = None, client=None) -> dict:
    raw = ask(s, {"context": context}, _CONTINUITY_Q, images=images or None, client=client)
    relation, conf = _choice(raw, "relation", _CONTINUITY_Q["relation"]["criteria"])
    level, text = _level(raw, "change_magnitude")
    return {"relation": relation, "shared_subjects": _yes(raw, "shared_subjects"), "change_level": level,
            "change_text": text, "confidence": conf, "details": raw}


def video_segment(s: Settings, summary: str, frames: list[str], duration_s: float | None = None,
                  min_duration_s: float = 0.5, client=None) -> dict:
    raw = ask(s, {"summary": summary}, _SEGMENT_Q, images=frames, client=client)
    verdict, conf = _choice(raw, "verdict", _SEGMENT_Q["verdict"]["criteria"])
    highlight, complete = _yes(raw, "is_highlight"), _yes(raw, "self_contained")
    level, text = _level(raw, "quality")
    # Contradiction: called a highlight but judged not meaningful, or vice versa.
    if (highlight >= HIGHLIGHT_ACCEPT and verdict == "reject") or \
            (highlight < 1 - HIGHLIGHT_ACCEPT and verdict == "accept"):
        verdict = "flag_review"
    # A confident, complete highlight is accepted even when d1 hedged; a too-short clip never is.
    elif verdict == "needs_evidence" and highlight >= HIGHLIGHT_ACCEPT and complete >= COMPLETE_ACTION \
            and (duration_s is None or duration_s >= min_duration_s):
        verdict = "accept"
    elif verdict == "accept" and duration_s is not None and duration_s < min_duration_s:
        verdict = "needs_evidence"
    return {"verdict": verdict, "is_highlight": highlight, "self_contained": complete, "quality_level": level,
            "quality_text": text, "confidence": conf, "details": raw}


def music_sequence(s: Settings, plan: str, client=None) -> dict:
    raw = ask(s, {"plan": plan}, _SEQUENCE_Q, client=client)
    action, conf = _choice(raw, "action", _SEQUENCE_Q["action"]["criteria"])
    concern, _ = _choice(raw, "concern", _SEQUENCE_Q["concern"]["criteria"])
    return {"action": action, "concern": concern, "confidence": conf, "details": raw}


def music_mood(s: Settings, context: str, audio_pcm16_b64: str, client=None) -> dict:
    """``audio_pcm16_b64``: 16 kHz mono int16 PCM; sent as a WAV of at most 30 s."""
    pcm = base64.b64decode(audio_pcm16_b64, validate=True)[: MOOD_MAX_S * MOOD_SR * 2]
    if not pcm:
        raise D1Error("audio decoded to zero samples")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(MOOD_SR)
        w.writeframes(pcm)
    raw = ask(s, {"context": context}, _MOOD_Q, audio_wav=buf.getvalue(), client=client)
    mood, conf = _choice(raw, "mood", _MOOD_Q["mood"]["criteria"])
    level, _ = _level(raw, "energy")
    return {"mood": mood, "energy_level": level, "builds": _yes(raw, "builds"), "confidence": conf,
            "details": raw}


def shot_look(s: Settings, context: str, frame: str, client=None) -> dict:
    """Colour look for one shot from its middle frame; ``exposure_level`` 0 dark, 1 fine, 2 bright."""
    raw = ask(s, {"context": context}, _LOOK_Q, images=[frame], client=client)
    look, conf = _choice(raw, "look", _LOOK_Q["look"]["criteria"])
    level, _ = _level(raw, "exposure")
    return {"look": look, "exposure_level": level, "confidence": conf, "details": raw}


TOOLS = {
    "decision_video_region": video_region,
    "decision_video_boundary": video_boundary,
    "decision_video_continuity": video_continuity,
    "decision_video_segment": video_segment,
    "decision_music_sequence": music_sequence,
    "decision_music_mood": music_mood,
    "decision_shot_look": shot_look,
}
