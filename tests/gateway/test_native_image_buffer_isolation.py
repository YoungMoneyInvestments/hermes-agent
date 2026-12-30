from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


def _make_runner() -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")},
    )
    runner.adapters = {}
    runner._model = "openai/gpt-4.1-mini"
    runner._base_url = None
    runner._decide_image_input_mode = lambda **_: "native"
    return runner


def _source(chat_id: str) -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        chat_type="private",
        user_name=f"user-{chat_id}",
    )


def _image_event(source: SessionSource, path: str) -> MessageEvent:
    return MessageEvent(
        text="see image",
        message_type=MessageType.PHOTO,
        source=source,
        media_urls=[path],
        media_types=["image/png"],
    )


@pytest.mark.asyncio
async def test_native_image_buffer_isolated_per_session():
    runner = _make_runner()
    source_a = _source("chat-a")
    source_b = _source("chat-b")

    await runner._prepare_inbound_message_text(
        event=_image_event(source_a, "/tmp/a.png"),
        source=source_a,
        history=[],
    )
    await runner._prepare_inbound_message_text(
        event=_image_event(source_b, "/tmp/b.png"),
        source=source_b,
        history=[],
    )

    assert runner._consume_pending_native_image_paths(build_session_key(source_a)) == ["/tmp/a.png"]
    assert runner._consume_pending_native_image_paths(build_session_key(source_b)) == ["/tmp/b.png"]


@pytest.mark.asyncio
async def test_native_image_buffer_not_cleared_by_other_sessions_without_images():
    runner = _make_runner()
    source_a = _source("chat-a")
    source_b = _source("chat-b")

    await runner._prepare_inbound_message_text(
        event=_image_event(source_a, "/tmp/a.png"),
        source=source_a,
        history=[],
    )
    await runner._prepare_inbound_message_text(
        event=MessageEvent(text="plain text", source=source_b),
        source=source_b,
        history=[],
    )

    assert runner._consume_pending_native_image_paths(build_session_key(source_a)) == ["/tmp/a.png"]
    assert runner._consume_pending_native_image_paths(build_session_key(source_b)) == []


@pytest.mark.asyncio
async def test_native_image_buffer_uses_resolved_session_key_when_provided():
    runner = _make_runner()
    source = _source("chat-a")
    runner._session_key_for_source = lambda _source: "source-derived-key"

    await runner._prepare_inbound_message_text(
        event=_image_event(source, "/tmp/a.png"),
        source=source,
        history=[],
        session_key="canonical-session-key",
    )

    assert runner._consume_pending_native_image_paths("source-derived-key") == []
    assert runner._consume_pending_native_image_paths("canonical-session-key") == ["/tmp/a.png"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_opted_in_video_uses_native_frames_and_keeps_transcript_literal(monkeypatch, enabled):
    from gateway import inbound_video
    from hermes_cli import config

    runner = _make_runner()
    source = _source("chat-video")
    monkeypatch.setattr(config, "load_config", lambda: {"video_attachment_evidence": enabled})
    extractor = Mock(return_value=(["/tmp/frame.jpg"], [0.75], "Spoken @file:literal evidence"))
    monkeypatch.setattr(inbound_video, "extract_video_evidence", extractor)
    expand = AsyncMock(return_value="expanded")
    monkeypatch.setattr(runner, "_expand_inbound_context_references", expand)
    event = MessageEvent(
        text="Describe this clip",
        message_type=MessageType.VIDEO,
        source=source,
        media_urls=["/tmp/clip.mp4"],
        media_types=["video/mp4"],
    )

    text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
    frames = runner._consume_pending_native_image_paths(build_session_key(source))
    assert "/tmp/clip.mp4" in text
    if enabled:
        extractor.assert_called_once_with("/tmp/clip.mp4", transcribe=True)
        assert frames == ["/tmp/frame.jpg"]
        assert "0.750s" in text and "Spoken @file:literal evidence" in text
    else:
        extractor.assert_not_called()
        assert not frames and "Spoken @file:literal evidence" not in text
    expand.assert_not_awaited()
