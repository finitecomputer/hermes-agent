import asyncio
import shutil
from pathlib import Path

from gateway.config import GatewayConfig, Platform, PlatformConfig, _apply_env_overrides
from gateway.platform_registry import platform_registry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from hermes_cli.plugins import discover_plugins
from plugins.platforms.finite.adapter import FiniteAdapter, _FinitecResult


def test_finite_plugin_registers_platform():
    discover_plugins(force=True)

    entry = platform_registry.get("finite")
    assert entry is not None
    assert entry.label == "Finite"
    assert entry.allowed_users_env == "FINITE_ALLOWED_USERS"
    assert entry.allow_all_env == "FINITE_ALLOW_ALL_USERS"
    assert entry.max_message_length == FiniteAdapter.MAX_MESSAGE_LENGTH

    platform = Platform("finite")
    assert platform.value == "finite"


def test_finite_can_load_as_user_installed_plugin(tmp_path, monkeypatch):
    bundled_plugins = tmp_path / "empty-bundled"
    (bundled_plugins / "platforms").mkdir(parents=True)
    hermes_home = tmp_path / "hermes-home"
    user_plugin_dir = hermes_home / "plugins" / "finite"
    user_plugin_dir.parent.mkdir(parents=True)
    source_plugin_dir = Path(__file__).resolve().parents[2] / "plugins" / "platforms" / "finite"
    shutil.copytree(source_plugin_dir, user_plugin_dir)
    (hermes_home / "config.yaml").write_text(
        "plugins:\n"
        "  enabled:\n"
        "    - finite-platform\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled_plugins))
    platform_registry.unregister("finite")

    discover_plugins(force=True)

    entry = platform_registry.get("finite")
    assert entry is not None
    assert entry.label == "Finite"
    assert entry.plugin_name == "finite-platform"


def test_finite_plugin_env_override_enables_platform(monkeypatch):
    monkeypatch.setenv("FINITE_AGENT_ID", "agent-smoke")
    monkeypatch.setenv("FINITEC_BIN", "/bin/true")
    discover_plugins(force=True)

    config = GatewayConfig()
    _apply_env_overrides(config)

    platform = Platform("finite")
    assert platform in config.platforms
    assert config.platforms[platform].enabled is True


def test_finite_does_not_auto_send_bare_local_file_paths(tmp_path):
    image = tmp_path / "check_mobile2.png"
    image.write_bytes(b"not-really-a-png")
    content = f"I found this previous attachment while debugging: {image}"

    base_paths, base_cleaned = BasePlatformAdapter.extract_local_files(content)
    assert base_paths == [str(image)]
    assert str(image) not in base_cleaned

    finite_paths, finite_cleaned = FiniteAdapter.extract_local_files(content)
    assert finite_paths == []
    assert finite_cleaned == content


def test_finite_still_allows_explicit_media_tags(tmp_path):
    image = tmp_path / "result.png"
    image.write_bytes(b"not-really-a-png")
    content = f"Here is the result.\nMEDIA:{image}"

    media, cleaned = FiniteAdapter.extract_media(content)

    assert media == [(str(image), False)]
    assert str(image) not in cleaned
    assert "Here is the result." in cleaned


def test_finite_media_senders_emit_attachment_metadata(tmp_path):
    image = tmp_path / "result.png"
    image.write_bytes(b"not-really-a-png")

    class RecordingFiniteAdapter(FiniteAdapter):
        def __init__(self):
            super().__init__(PlatformConfig(extra={"agent_id": "agent-smoke"}))
            self.sent = None

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            self.sent = {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
            }
            return SendResult(success=True, message_id="msg-1")

    adapter = RecordingFiniteAdapter()
    result = asyncio.run(
        adapter.send_image_file(
            "thread-1",
            str(image),
            caption="generated image",
            reply_to="user-msg-1",
            metadata={"thread_id": "thread-1"},
        )
    )

    assert result.success is True
    assert adapter.sent["chat_id"] == "thread-1"
    assert adapter.sent["content"] == "generated image"
    assert adapter.sent["reply_to"] == "user-msg-1"
    assert adapter.sent["metadata"]["_finite_kind"] == "media"
    assert adapter.sent["metadata"]["attachments"] == [
        {
            "type": "image",
            "path": str(image),
            "name": "result.png",
            "mime_type": "image/png",
        }
    ]


def test_finite_inbound_event_dispatches_message_and_acks():
    adapter = FiniteAdapter(PlatformConfig(extra={"agent_id": "agent-smoke"}))
    seen_events = []
    seen_cli_calls = []

    async def fake_handle_message(event):
        seen_events.append(event)

    async def fake_finitec_json(args, *, timeout):
        seen_cli_calls.append(args)
        return _FinitecResult(True, {"ok": True}, None, False)

    adapter.handle_message = fake_handle_message
    adapter._finitec_json = fake_finitec_json

    asyncio.run(
        adapter._handle_finite_event(
            {
                "id": "evt-1",
                "thread_id": "thread-1",
                "message_id": "msg-1",
                "user_id": "user-1",
                "user_name": "Paul",
                "body": "please inspect this",
                "metadata": {
                    "attachments": [
                        {
                            "path": "/tmp/screenshot.png",
                            "name": "screenshot.png",
                            "mime_type": "image/png",
                        }
                    ]
                },
            }
        )
    )

    assert len(seen_events) == 1
    event = seen_events[0]
    assert event.text == "please inspect this"
    assert event.source.platform.value == "finite"
    assert event.source.chat_id == "thread-1"
    assert event.source.user_id == "user-1"
    assert event.media_urls == ["/tmp/screenshot.png"]
    assert event.media_types == ["image/png"]
    assert seen_cli_calls == [
        [
            "gateway",
            "ack",
            "--agent-id",
            "agent-smoke",
            "--event-id",
            "evt-1",
        ]
    ]
