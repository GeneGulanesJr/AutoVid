"""The hosted d1 decision tools: request shape and the code-side verdict rules (offline, fake transport)."""
from __future__ import annotations

import base64
import json

import httpx
import pytest

from autovid import d1
from autovid._tool_shapes import MusicMoodOutput, VideoRegionOutput, VideoSegmentOutput
from autovid.config import Settings


def _client(answers: dict, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request, json.loads(request.content)))
        return httpx.Response(200, json={"model": "d1.2", "answers": answers, "usage": {}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def _s() -> Settings:
    return Settings(_env_file=None, liquid_api_key="k", decision_model="d1:latest")


def _choice(label, conf=0.8):
    return {"type": "choice", "choice": label, "confidence": conf, "probabilities": {}}


def _score(level, n=4):
    return {"type": "score", "score": level, "legend": {str(i): f"l{i}" for i in range(n)}, "confidence": 0.7}


def test_region_densify_halves_interval_and_sends_model_and_key() -> None:
    seen = []
    out = d1.video_region(_s(), '{"x":1}', current_interval_s=4.0, client=_client(
        {"action": _choice("densify"), "has_content": {"type": "noul", "noul": 0.9}, "ambiguity": _score(1)}, seen))
    VideoRegionOutput.model_validate(out)
    assert out["action"] == "densify" and out["suggested_interval_s"] == 2.0
    req, body = seen[0]
    assert req.url.path.endswith("/systemone") and req.headers["authorization"] == "Bearer k"
    assert body["model"] == "d1:latest" and body["state"] == {"region": '{"x":1}'}


def test_segment_contradiction_flags_review_and_frames_go_as_images() -> None:
    seen = []
    out = d1.video_segment(_s(), "a clip", ["QUJD"], client=_client({
        "verdict": _choice("reject"), "is_highlight": {"type": "noul", "noul": 0.9},
        "self_contained": {"type": "noul", "noul": 0.5}, "quality": _score(2)}, seen))
    VideoSegmentOutput.model_validate(out)
    assert out["verdict"] == "flag_review"     # "a highlight" yet "reject": a human decides
    assert seen[0][1]["images"] == [{"content_type": "image/jpeg", "base64": "QUJD"}]


def test_mood_sends_pcm_as_wav_audio() -> None:
    seen = []
    pcm = base64.b64encode(b"\x00\x01" * 16000).decode()
    out = d1.music_mood(_s(), "intro", pcm, client=_client({
        "mood": _choice("calm"), "energy": _score(0), "builds": {"type": "noul", "noul": 0.1}}, seen))
    MusicMoodOutput.model_validate(out)
    audio = seen[0][1]["audio"][0]
    assert audio["content_type"] == "audio/wav" and base64.b64decode(audio["base64"])[:4] == b"RIFF"


def test_errors_become_d1error() -> None:
    with pytest.raises(d1.D1Error, match="LIQUID_API_KEY"):
        d1.ask(Settings(_env_file=None, liquid_api_key=""), {}, {})
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="nope")))
    with pytest.raises(d1.D1Error, match="401"):
        d1.ask(_s(), {}, {}, client=bad)
    with pytest.raises(d1.D1Error, match="label"):   # a label outside the criteria never passes
        d1.music_sequence(_s(), "p", client=_client({"action": _choice("dance"), "concern": _choice("none")}, []))


def test_shot_look_sends_the_frame_and_reads_exposure() -> None:
    from autovid._tool_shapes import ShotLookOutput
    seen = []
    out = d1.shot_look(_s(), "drone over river", "QUJD", client=_client(
        {"look": _choice("lush"), "exposure": _score(0, 3)}, seen))
    ShotLookOutput.model_validate(out)
    assert (out["look"], out["exposure_level"]) == ("lush", 0)
    assert seen[0][1]["images"][0]["base64"] == "QUJD"
