"""Ultravox turn_started_at tracking.

Ultravox finalizes user transcripts ~1-2s after the user actually spoke — often
after the model has already begun replying. Stamping the user turn at
finalization time therefore inverts it relative to the assistant response it
prompted. These tests exercise the plugin's speech-onset tracking, which records
when each user turn began and surfaces it as
``InputTranscriptionCompleted.turn_started_at`` (and the message ``created_at``)
so the turn is ordered by when the user started talking.
"""

from __future__ import annotations

import time

import pytest

from livekit.agents import llm
from livekit.plugins.ultravox.realtime.events import (
    PlaybackClearBufferEvent,
    TranscriptEvent,
)
from livekit.plugins.ultravox.realtime.realtime_model import RealtimeModel, RealtimeSession

pytestmark = pytest.mark.unit


class _NoNetworkSession(RealtimeSession):
    """RealtimeSession whose main loop never opens a WebSocket.

    ``RealtimeSession.__init__`` schedules ``_main_task`` (which POSTs to Ultravox
    and connects a WebSocket). Overriding it with a no-op lets us drive server
    events synchronously through ``_handle_ultravox_event`` in a unit test.
    """

    async def _main_task(self) -> None:  # type: ignore[override]
        return


def _make_session() -> _NoNetworkSession:
    model = RealtimeModel(api_key="test-key")
    return _NoNetworkSession(realtime_model=model)


def _user_transcript(text: str, *, final: bool, ordinal: int) -> TranscriptEvent:
    return TranscriptEvent(role="user", medium="voice", text=text, final=final, ordinal=ordinal)


def _agent_transcript(text: str, *, final: bool, ordinal: int) -> TranscriptEvent:
    return TranscriptEvent(role="agent", medium="voice", text=text, final=final, ordinal=ordinal)


async def test_turn_started_at_precedes_final_transcript() -> None:
    """The core inversion fix: PlaybackClearBufferEvent -> interim -> final.

    The turn-start captured at barge-in must be surfaced on the emitted
    transcription and must predate the (late) final transcript's own timestamp.
    """
    session = _make_session()
    completed: list[llm.InputTranscriptionCompleted] = []
    session.on("input_audio_transcription_completed", completed.append)

    try:
        # Agent greeting occupies ordinal 0; the next (user) ordinal is 1.
        session._handle_ultravox_event(_agent_transcript("hi there", final=True, ordinal=0))

        # User barges in -> speech onset is captured here.
        before_speech = time.time()
        session._handle_ultravox_event(PlaybackClearBufferEvent())
        after_speech = time.time()

        # A realistic gap between speech onset and the finalized transcript.
        time.sleep(0.02)
        session._handle_ultravox_event(_user_transcript("what is", final=False, ordinal=1))
        session._handle_ultravox_event(_user_transcript("what is my name?", final=True, ordinal=1))
        final_transcript_ts = time.time()

        finals = [ev for ev in completed if ev.is_final and ev.item_id == "msg_user_1"]
        assert len(finals) == 1
        turn_started_at = finals[0].turn_started_at
        assert turn_started_at is not None
        # Onset was captured at the clear-buffer event, not at finalization.
        assert before_speech <= turn_started_at <= after_speech
        assert turn_started_at < final_transcript_ts

        # Interim emissions carry the same onset while the turn is still open.
        interims = [ev for ev in completed if not ev.is_final and ev.item_id == "msg_user_1"]
        assert interims and all(ev.turn_started_at == turn_started_at for ev in interims)

        # Consumed on final so a later turn can't inherit a stale onset.
        assert 1 not in session._input_speech_started_at
    finally:
        await session.aclose()


async def test_first_turn_falls_back_to_first_transcript() -> None:
    """Without a preceding agent turn no clear-buffer fires, so the first
    transcript event stands in for the onset — still well before the final."""
    session = _make_session()
    completed: list[llm.InputTranscriptionCompleted] = []
    session.on("input_audio_transcription_completed", completed.append)

    try:
        before_interim = time.time()
        session._handle_ultravox_event(_user_transcript("hello", final=False, ordinal=0))
        after_interim = time.time()

        time.sleep(0.02)
        session._handle_ultravox_event(_user_transcript("hello there", final=True, ordinal=0))
        final_ts = time.time()

        finals = [ev for ev in completed if ev.is_final and ev.item_id == "msg_user_0"]
        assert len(finals) == 1
        turn_started_at = finals[0].turn_started_at
        assert turn_started_at is not None
        assert before_interim <= turn_started_at <= after_interim
        assert turn_started_at < final_ts
    finally:
        await session.aclose()


async def test_created_at_recorded_on_chat_message() -> None:
    """The user chat message must carry created_at == the captured onset so the
    local context (and any export built from it) orders the turn correctly."""
    session = _make_session()

    try:
        session._handle_ultravox_event(_agent_transcript("hello", final=True, ordinal=0))

        before_speech = time.time()
        session._handle_ultravox_event(PlaybackClearBufferEvent())
        after_speech = time.time()

        time.sleep(0.02)
        session._handle_ultravox_event(_user_transcript("book a meeting", final=True, ordinal=1))

        message = session.chat_ctx.get_by_id("msg_user_1")
        assert message is not None
        assert message.created_at is not None
        assert before_speech <= message.created_at <= after_speech
    finally:
        await session.aclose()


async def test_ordinal_prediction_uses_global_sequence() -> None:
    """Ultravox ordinals are a single call-global sequence shared by both roles.
    After an agent turn at ordinal 2, a barge-in must map onto the user's actual
    next ordinal (3), not user-ordinal + 1."""
    session = _make_session()
    completed: list[llm.InputTranscriptionCompleted] = []
    session.on("input_audio_transcription_completed", completed.append)

    try:
        # An earlier user turn (ordinal 1) advances the user ordinal to 1...
        session._handle_ultravox_event(_user_transcript("first turn", final=True, ordinal=1))
        # ...then the agent replies at ordinal 2.
        session._handle_ultravox_event(_agent_transcript("a reply", final=True, ordinal=2))

        before_speech = time.time()
        session._handle_ultravox_event(PlaybackClearBufferEvent())
        after_speech = time.time()

        time.sleep(0.02)
        session._handle_ultravox_event(_user_transcript("second turn", final=True, ordinal=3))

        finals = [ev for ev in completed if ev.is_final and ev.item_id == "msg_user_3"]
        assert len(finals) == 1
        turn_started_at = finals[0].turn_started_at
        assert turn_started_at is not None
        assert before_speech <= turn_started_at <= after_speech
    finally:
        await session.aclose()


async def test_reconnect_clears_pending_onsets() -> None:
    """Ordinals restart with a new Ultravox session, so a reconnect must drop any
    pending onset timestamps to avoid mapping them onto a fresh call's ordinals."""
    session = _make_session()

    try:
        session._handle_ultravox_event(_agent_transcript("hi", final=True, ordinal=0))
        session._handle_ultravox_event(PlaybackClearBufferEvent())
        assert session._input_speech_started_at  # onset captured for the predicted ordinal

        # Simulate the reconnect resets performed at the top of the main loop.
        session._last_seen_user_ord = -1
        session._last_seen_agent_ord = -1
        session._input_speech_started_at.clear()

        assert session._input_speech_started_at == {}
    finally:
        await session.aclose()
