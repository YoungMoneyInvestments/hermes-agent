from unittest.mock import Mock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


@pytest.mark.asyncio
@pytest.mark.parametrize("platform, chat_type, request_text, enabled, expected", [
    (Platform.DISCORD, "dm", "What did the attached voice note say?", True, "Seven apples."),
    (Platform.TELEGRAM, "dm", "Please transcribe this recording.", True, "Seven apples."),
    (Platform.TELEGRAM, "private", "What does this voice message say?", True, "Seven apples."),
    (Platform.DISCORD, "group", "What did this voice note say?", True, None),
    (Platform.DISCORD, "dm", "Summarize this voice note.", True, None),
    (Platform.TELEGRAM, "dm", "What did this voice note say?", False, None),
])
async def test_direct_whisper_reply(monkeypatch, platform, chat_type, request_text, enabled, expected):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    source = SessionSource(platform=platform, chat_id="private-fixture", chat_type=chat_type)
    event = MessageEvent(
        text=request_text, message_type=MessageType.AUDIO, source=source,
        media_urls=["/fixtures/voice.wav"], media_types=["audio/wav"],
    )
    local_stt = Mock(return_value={"success": True, "transcript": "Seven apples."})
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"direct_voice_transcripts": enabled})
    monkeypatch.setattr("gateway.run_inbound.rehome_inbound_media", lambda _: None)
    monkeypatch.setattr("tools.transcription_tools.transcribe_audio_local_fallback", local_stt)

    assert await runner._direct_voice_transcript(event, source) == expected
    if expected:
        local_stt.assert_called_once_with("/fixtures/voice.wav")
    else:
        local_stt.assert_not_called()
