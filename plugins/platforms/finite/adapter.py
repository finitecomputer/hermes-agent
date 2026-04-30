"""Finite messaging platform adapter.

Finite is a local/web product surface backed by the Finite relay. The adapter
deliberately talks through the `finitec` CLI instead of importing Finite
internals, so a Hermes gateway can run anywhere the relay CLI exists.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)

logger = logging.getLogger(__name__)


def check_requirements() -> bool:
    """Finite works when finitec is on PATH, configured, or in a sibling repo."""
    if os.getenv("FINITEC_BIN"):
        return True
    if shutil.which("finitec"):
        return True
    repo = _sibling_finite_repo()
    return bool(repo and (repo / "Cargo.toml").exists())


def validate_config(config: PlatformConfig) -> bool:
    """Return True when the adapter has enough config to connect."""
    extra = getattr(config, "extra", {}) or {}
    return bool(extra.get("agent_id") or os.getenv("FINITE_AGENT_ID"))


def is_connected(config: PlatformConfig) -> bool:
    return validate_config(config) and check_requirements()


# Keep the old helper name as an alias for existing tests/imports.
check_finite_requirements = check_requirements


class FiniteAdapter(BasePlatformAdapter):
    """Poll finitec for inbound web-chat messages and deliver replies back."""

    MAX_MESSAGE_LENGTH = 12000
    SUPPORTS_MESSAGE_EDITING = True

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform("finite"))
        self.agent_id = str(
            config.extra.get("agent_id")
            or os.getenv("FINITE_AGENT_ID")
            or ""
        ).strip()
        self.poll_timeout_secs = int(config.extra.get("poll_timeout_secs", 20))
        self.poll_limit = int(config.extra.get("poll_limit", 10))
        self._poll_task: Optional[asyncio.Task] = None
        self._typing_message_by_chat: Dict[str, str] = {}
        self._typing_locks: Dict[str, asyncio.Lock] = {}
        self._finitec_cmd, self._finitec_cwd = _resolve_finitec_command(
            config.extra.get("finitec_bin")
        )

    async def connect(self) -> bool:
        if not self.agent_id:
            logger.error("[finite] FINITE_AGENT_ID is required")
            return False
        if not self._finitec_cmd:
            logger.error("[finite] finitec not found")
            return False

        self._mark_connected()
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info("[finite] Connected for agent %s", self.agent_id)
        return True

    async def disconnect(self) -> None:
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        await self.cancel_background_tasks()
        self._mark_disconnected()
        logger.info("[finite] Disconnected")

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        thread_id = self._thread_id(chat_id, metadata)
        meta = self._message_metadata(metadata)
        kind = str(meta.pop("_finite_kind", "") or self._infer_kind(content))
        status = str(meta.pop("_finite_status", "") or self._infer_status(content))
        args = [
            "gateway",
            "send",
            "--agent-id",
            self.agent_id,
            "--thread-id",
            thread_id,
            "--body",
            content,
            "--kind",
            kind,
            "--status",
            status,
            "--metadata-json",
            json.dumps(meta, ensure_ascii=False),
        ]
        if reply_to:
            args.extend(["--reply-to-message-id", reply_to])
        result = await self._finitec_json(args, timeout=30)
        if not result.ok:
            return SendResult(success=False, error=result.error, retryable=result.retryable)
        return SendResult(
            success=True,
            message_id=str(result.data.get("id") or "") or None,
            raw_response=result.data,
        )

    async def edit_message(
        self,
        chat_id: str,
        message_id: str,
        content: str,
        *,
        finalize: bool = False,
    ) -> SendResult:
        status = "complete" if finalize else "running"
        result = await self._finitec_json(
            [
                "gateway",
                "edit",
                "--agent-id",
                self.agent_id,
                "--message-id",
                message_id,
                "--body",
                content,
                "--status",
                status,
            ],
            timeout=30,
        )
        if not result.ok:
            return SendResult(success=False, error=result.error, retryable=result.retryable)
        return SendResult(
            success=True,
            message_id=str(result.data.get("id") or message_id),
            raw_response=result.data,
        )

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        lock = self._typing_lock(chat_id)
        async with lock:
            if chat_id in self._typing_message_by_chat:
                return
            send_task = asyncio.create_task(
                self.send(
                    chat_id=chat_id,
                    content="Hermes is working",
                    metadata={
                        **(metadata or {}),
                        "_finite_kind": "status",
                        "_finite_status": "running",
                    },
                )
            )
            try:
                result = await asyncio.shield(send_task)
            except asyncio.CancelledError:
                try:
                    result = await send_task
                except Exception:
                    raise
                if result.success and result.message_id:
                    await asyncio.shield(
                        self.edit_message(
                            chat_id=chat_id,
                            message_id=result.message_id,
                            content="",
                            finalize=True,
                        )
                    )
                raise
            if result.success and result.message_id:
                self._typing_message_by_chat[chat_id] = result.message_id

    async def stop_typing(self, chat_id: str) -> None:
        lock = self._typing_lock(chat_id)
        async with lock:
            message_id = self._typing_message_by_chat.pop(chat_id, None)
            if not message_id:
                return
            await self.edit_message(
                chat_id=chat_id,
                message_id=message_id,
                content="",
                finalize=True,
            )

    async def send_image(
        self,
        chat_id: str,
        image_url: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return await self._send_media(
            chat_id,
            caption or "",
            {"type": "image", "url": image_url, "name": caption or "image"},
            reply_to=reply_to,
            metadata=metadata,
        )

    async def send_image_file(
        self,
        chat_id: str,
        image_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return await self._send_media(
            chat_id,
            caption or "",
            _local_attachment(image_path, "image"),
            reply_to=reply_to,
            metadata=metadata,
        )

    async def send_video(
        self,
        chat_id: str,
        video_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return await self._send_media(
            chat_id,
            caption or "",
            _local_attachment(video_path, "video"),
            reply_to=reply_to,
            metadata=metadata,
        )

    async def send_voice(
        self,
        chat_id: str,
        audio_path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return await self._send_media(
            chat_id,
            "",
            _local_attachment(audio_path, "audio"),
            metadata=metadata,
        )

    async def send_document(
        self,
        chat_id: str,
        file_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return await self._send_media(
            chat_id,
            caption or "",
            _local_attachment(file_path, "file"),
            reply_to=reply_to,
            metadata=metadata,
        )

    @staticmethod
    def extract_local_files(content: str):
        """Disable implicit local-path delivery for Finite chat.

        Finite injects local attachment paths into inbound event metadata so
        Hermes can inspect uploaded files. If the assistant later mentions one
        of those paths while explaining context, the generic gateway heuristic
        would otherwise send that same file back as a new native attachment.
        Explicit MEDIA:/path tags still use the normal media delivery path.
        """
        return [], content

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        return {"id": chat_id, "name": chat_id, "type": "finite"}

    async def _poll_loop(self) -> None:
        while self.is_connected:
            result = await self._finitec_json(
                [
                    "gateway",
                    "poll",
                    "--agent-id",
                    self.agent_id,
                    "--limit",
                    str(self.poll_limit),
                    "--timeout-secs",
                    str(self.poll_timeout_secs),
                ],
                timeout=self.poll_timeout_secs + 15,
            )
            if not result.ok:
                logger.warning("[finite] poll failed: %s", result.error)
                await asyncio.sleep(2.0)
                continue

            events = result.data.get("events") or []
            for raw_event in events:
                try:
                    await self._handle_finite_event(raw_event)
                except Exception as exc:
                    logger.error("[finite] failed to dispatch event: %s", exc, exc_info=True)

    async def _handle_finite_event(self, raw_event: Dict[str, Any]) -> None:
        thread_id = str(raw_event.get("thread_id") or "")
        if not thread_id:
            return
        metadata = raw_event.get("metadata") or {}
        attachments = metadata.get("attachments") if isinstance(metadata, dict) else []
        media_urls, media_types = _event_media(attachments if isinstance(attachments, list) else [])
        source = self.build_source(
            chat_id=thread_id,
            chat_name=thread_id,
            chat_type="dm",
            user_id=str(raw_event.get("user_id") or "finite-user"),
            user_name=str(raw_event.get("user_name") or "Finite user"),
            thread_id=thread_id,
        )
        event = MessageEvent(
            text=str(raw_event.get("body") or ""),
            message_type=_message_type_for_media(media_types),
            source=source,
            raw_message=raw_event,
            message_id=str(raw_event.get("message_id") or raw_event.get("id") or ""),
            media_urls=media_urls,
            media_types=media_types,
        )
        await self.handle_message(event)
        event_id = str(raw_event.get("id") or "")
        if event_id:
            await self._finitec_json(
                [
                    "gateway",
                    "ack",
                    "--agent-id",
                    self.agent_id,
                    "--event-id",
                    event_id,
                ],
                timeout=15,
            )

    async def _send_media(
        self,
        chat_id: str,
        body: str,
        attachment: Dict[str, Any],
        *,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        meta = self._message_metadata(metadata)
        attachments = list(meta.get("attachments") or [])
        attachments.append(attachment)
        meta["attachments"] = attachments
        meta["_finite_kind"] = "media"
        return await self.send(chat_id=chat_id, content=body, reply_to=reply_to, metadata=meta)

    def _thread_id(self, chat_id: str, metadata: Optional[Dict[str, Any]]) -> str:
        if isinstance(metadata, dict) and metadata.get("thread_id"):
            return str(metadata["thread_id"])
        return chat_id

    def _message_metadata(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(metadata, dict):
            return dict(metadata)
        return {}

    def _typing_lock(self, chat_id: str) -> asyncio.Lock:
        lock = self._typing_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._typing_locks[chat_id] = lock
        return lock

    def _infer_kind(self, content: str) -> str:
        stripped = content.strip()
        if not stripped:
            return "message"
        if stripped == "Hermes is working":
            return "status"
        first = stripped.splitlines()[0]
        if first.startswith(("⚙", "🔧", "🛠", "🔍", "🔎", "📖", "💻", "🌐", "⚡")):
            return "tool"
        return "message"

    def _infer_status(self, content: str) -> str:
        return "running" if "▉" in content else "complete"

    async def _finitec_json(self, args: List[str], *, timeout: int) -> "_FinitecResult":
        if not self._finitec_cmd:
            return _FinitecResult(False, {}, "finitec not configured", False)
        command = [*self._finitec_cmd, *args]
        env = os.environ.copy()
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(self._finitec_cwd) if self._finitec_cwd else None,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            return _FinitecResult(False, {}, "finitec timed out", True)
        except FileNotFoundError as exc:
            return _FinitecResult(False, {}, str(exc), False)
        except Exception as exc:
            return _FinitecResult(False, {}, str(exc), True)

        stdout_text = stdout.decode("utf-8", errors="replace").strip()
        stderr_text = stderr.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            return _FinitecResult(
                False,
                {},
                stderr_text or stdout_text or f"finitec exited {proc.returncode}",
                _is_retryable_cli_error(stderr_text or stdout_text),
            )
        if not stdout_text:
            return _FinitecResult(True, {}, None, False)
        try:
            return _FinitecResult(True, json.loads(stdout_text.splitlines()[-1]), None, False)
        except json.JSONDecodeError as exc:
            return _FinitecResult(False, {}, f"finitec returned invalid JSON: {exc}", False)


class _FinitecResult:
    def __init__(
        self,
        ok: bool,
        data: Dict[str, Any],
        error: Optional[str],
        retryable: bool,
    ):
        self.ok = ok
        self.data = data
        self.error = error
        self.retryable = retryable


def _resolve_finitec_command(configured: Optional[str]) -> tuple[List[str], Optional[Path]]:
    raw = str(configured or os.getenv("FINITEC_BIN") or "").strip()
    if raw:
        return shlex.split(raw), None
    path = shutil.which("finitec")
    if path:
        return [path], None
    repo = _sibling_finite_repo()
    if repo:
        debug_bin = repo / "target" / "debug" / "finitec"
        if debug_bin.exists():
            return [str(debug_bin)], None
        if shutil.which("cargo"):
            return ["cargo", "run", "-q", "-p", "finitec", "--"], repo
    return [], None


def _sibling_finite_repo() -> Optional[Path]:
    """Find a sibling finitesmol checkout for local development only."""
    for parent in Path(__file__).resolve().parents:
        sibling = parent.parent / "finitesmol"
        if sibling.exists():
            return sibling
    return None


def _event_media(attachments: List[Any]) -> tuple[List[str], List[str]]:
    urls: List[str] = []
    types: List[str] = []
    for item in attachments:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        url = str(item.get("url") or "").strip()
        media_ref = path or url
        if not media_ref:
            continue
        urls.append(media_ref)
        types.append(str(item.get("mime_type") or item.get("mimeType") or "application/octet-stream"))
    return urls, types


def _message_type_for_media(media_types: List[str]) -> MessageType:
    if not media_types:
        return MessageType.TEXT
    first = media_types[0]
    if first.startswith("image/"):
        return MessageType.PHOTO
    if first.startswith("video/"):
        return MessageType.VIDEO
    if first.startswith("audio/"):
        return MessageType.AUDIO
    return MessageType.DOCUMENT


def _local_attachment(path: str, kind: str) -> Dict[str, Any]:
    p = Path(path)
    return {
        "type": kind,
        "path": str(p),
        "name": p.name or kind,
        "mime_type": _mime_type_for_path(p),
    }


def _mime_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".json": "application/json",
    }.get(suffix, "application/octet-stream")


def _is_retryable_cli_error(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ("timed out", "connection", "temporarily", "busy"))


def register(ctx) -> None:
    """Plugin entry point called by Hermes plugin discovery."""
    ctx.register_platform(
        name="finite",
        label="Finite",
        adapter_factory=lambda cfg: FiniteAdapter(cfg),
        check_fn=check_requirements,
        validate_config=validate_config,
        is_connected=is_connected,
        required_env=["FINITE_AGENT_ID"],
        allowed_users_env="FINITE_ALLOWED_USERS",
        allow_all_env="FINITE_ALLOW_ALL_USERS",
        max_message_length=FiniteAdapter.MAX_MESSAGE_LENGTH,
        emoji="🤖",
        platform_hint=(
            "You are chatting through Finite Computer. "
            "The user can see normal markdown. "
            "When you create or need to deliver a local image, video, audio, "
            "or document, include an explicit MEDIA:/absolute/path tag so "
            "Hermes can send it as a native Finite chat attachment. "
            "When you publish or run a local web app, tell the user the "
            "published app name or URL so Finite can show it in the browser preview."
        ),
    )
