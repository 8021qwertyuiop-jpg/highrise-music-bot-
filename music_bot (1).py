#!/usr/bin/env python3
"""
Highrise music bot: song queue + chat requests + its own audio stream.

How the audio works (important):
    The Highrise Bot API cannot play audio. It can only chat, emote, react,
    moderate, move, and so on. Room music comes from the room's RADIO, which
    the room owner points at a stream URL.

    So this program does two jobs in one process:
      1) serves a continuous MP3 stream at  /stream.mp3  (and /radio.pls)
      2) runs the Highrise bot that takes requests in chat and feeds the queue

    The room owner sets the room radio once to this server's /radio.pls URL.
    After that, whatever the bot queues is what the room hears.

Run:
    HIGHRISE_TOKEN=... ROOM_ID=... python music_bot.py

Environment:
    HIGHRISE_TOKEN   bot API token (secret, never share it)
    ROOM_ID          the room the bot joins
    PORT             HTTP port for the stream (hosts usually set this)
    PUBLIC_URL       optional, e.g. https://mybot.onrender.com
    SONGS            songs to play, one per line or separated by ';':
                     Title|https://example.com/song.mp3
                     (a bare URL is fine too; the file name becomes the title)
    MUSIC_DIR        optional folder with audio files on the server (default: library)
    BITRATE          mp3 bitrate in kbps (default 48; 48 kbps mono fits
                     Render's 5 GB/month free bandwidth)
    CHANNELS         1 mono or 2 stereo (default 1)
    MAX_LISTENERS    refuse listeners past this many (default 6), so a busy
                     room cannot burn the month's bandwidth
    ADMIN_USERNAMES  comma separated extra admins (room mods/designers always can)
    ICECAST_URL      optional, stream to an external Icecast server instead of
                     serving here, e.g. icecast://source:pass@host:8000/live
    WELCOME          1 = whisper the command list to people who join
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote
from typing import Callable, Iterable

from aiohttp import web
from highrise import BaseBot, User
from highrise.__main__ import BotDefinition, main as run_bots

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".flac", ".wma"}

HELP_LINES = [
    "🎵 أوامر البوت:",
    "!play <اسم الأغنية> — تطلب أغنية",
    "!queue — اللي جاي في الطابور",
    "!np — الأغنية اللي شغالة دلوقتي",
    "!radio — لينك الراديو",
    "!skip — تخطي الأغنية (للمشرفين)",
    "!stop — وقف الموسيقى (للمشرفين)",
    "!reload — يقرا مجلد الأغاني من جديد (للمشرفين)",
]


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------


@dataclass
class Config:
    token: str = ""
    room_id: str = ""
    port: int = 8080
    public_url: str = ""
    music_dir: Path = Path("library")
    songs: list[tuple[str, str]] = field(default_factory=list)
    bitrate: int = 48
    channels: int = 1
    max_listeners: int = 6
    admins: set[str] = field(default_factory=set)
    icecast_url: str = ""
    welcome: bool = False
    idle_grace_seconds: int = 120
    state_file: Path = Path("data/state.json")

    @classmethod
    def from_env(cls) -> "Config":
        admins = {
            name.strip().lower()
            for name in os.environ.get("ADMIN_USERNAMES", "").split(",")
            if name.strip()
        }
        return cls(
            token=os.environ.get("HIGHRISE_TOKEN", "").strip(),
            room_id=os.environ.get("ROOM_ID", "").strip(),
            port=int(os.environ.get("PORT", "8080")),
            public_url=os.environ.get("PUBLIC_URL", "").strip().rstrip("/"),
            music_dir=Path(os.environ.get("MUSIC_DIR", "library")),
            songs=parse_songs(os.environ.get("SONGS", "")),
            bitrate=int(os.environ.get("BITRATE", "48")),
            channels=int(os.environ.get("CHANNELS", "1")),
            max_listeners=int(os.environ.get("MAX_LISTENERS", "6")),
            admins=admins,
            icecast_url=os.environ.get("ICECAST_URL", "").strip(),
            welcome=os.environ.get("WELCOME", "0") == "1",
            idle_grace_seconds=int(os.environ.get("IDLE_GRACE_SECONDS", "120")),
        )


# --------------------------------------------------------------------------
# library
# --------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Fold Arabic spelling variants and strip punctuation, for matching."""
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"[\u064b-\u0652\u0640]", "", text)  # tashkeel + tatweel
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Track:
    source: str  # a local path or an http(s) url
    title: str


class Library:
    def __init__(self, folder: Path, songs: list[tuple[str, str]] | None = None):
        self.folder = folder
        self.remote = list(songs or [])
        self.tracks: list[Track] = []
        self.refresh()

    def refresh(self) -> None:
        found: list[Track] = [Track(source=url, title=title) for title, url in self.remote]
        if self.folder.is_dir():
            for path in sorted(self.folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                    found.append(Track(source=str(path), title=pretty_title(path)))
        self.tracks = found

    def random_track(self) -> Track | None:
        return random.choice(self.tracks) if self.tracks else None

    def search(self, query: str, limit: int = 8) -> list[Track]:
        needle = normalize(query)
        if not needle:
            return []
        scored: list[tuple[float, Track]] = []
        for track in self.tracks:
            hay = normalize(track.title)
            if needle == hay:
                score = 100.0
            elif hay.startswith(needle):
                score = 80.0
            elif needle in hay:
                score = 60.0
            elif all(word in hay for word in needle.split()):
                score = 40.0
            else:
                score = 0.0
            if score:
                scored.append((score, track))
        scored.sort(key=lambda item: (-item[0], item[1].title))
        return [track for _, track in scored[:limit]]


def title_from_url(url: str) -> str:
    name = url.split("?")[0].split("#")[0].rstrip("/").split("/")[-1]
    name = unquote(name)
    name = re.sub(r"\.[a-z0-9]{2,5}$", "", name, flags=re.IGNORECASE)
    return pretty_title(Path(name)) or "Track"


DRIVE_RE = re.compile(
    r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:export=download&)?id=)"
    r"([A-Za-z0-9_-]{10,})"
)


def normalize_song_url(url: str) -> str:
    """Turn a Google Drive share link into a link ffmpeg can read. The file has
    to be shared as "anyone with the link"."""
    match = DRIVE_RE.search(url)
    if match:
        return f"https://drive.google.com/uc?export=download&id={match.group(1)}"
    return url


def parse_songs(raw: str) -> list[tuple[str, str]]:
    """Parse the SONGS env var: entries split by newlines or ';', each either
    'Title|url' or a bare url."""
    songs: list[tuple[str, str]] = []
    for chunk in re.split(r"[;\n]", raw or ""):
        entry = chunk.strip()
        if not entry:
            continue
        if "|" in entry:
            title, url = entry.split("|", 1)
            title, url = title.strip(), url.strip()
        else:
            title, url = "", entry
        if not url.lower().startswith(("http://", "https://")):
            continue
        url = normalize_song_url(url)
        songs.append((title or title_from_url(url), url))
    return songs


def pretty_title(path: Path) -> str:
    name = path.stem.replace("_", " ").replace("-", " ").strip()
    name = re.sub(r"^\d{1,3}[\s.\-]+", "", name)  # leading track numbers
    return re.sub(r"\s+", " ", name) or path.stem


# --------------------------------------------------------------------------
# queue
# --------------------------------------------------------------------------


@dataclass
class QueueItem:
    track: Track
    requested_by: str = ""


class PlayQueue:
    def __init__(self, state_file: Path):
        self.items: list[QueueItem] = []
        self.history: list[str] = []
        self.state_file = state_file

    def add(self, track: Track, requested_by: str = "") -> int:
        self.items.append(QueueItem(track=track, requested_by=requested_by))
        self.save()
        return len(self.items)

    def pop_next(self) -> QueueItem | None:
        if not self.items:
            return None
        item = self.items.pop(0)
        self.history = ([item.track.title] + self.history)[:20]
        self.save()
        return item

    def clear(self) -> int:
        count = len(self.items)
        self.items.clear()
        self.save()
        return count

    def remove_at(self, index: int) -> QueueItem | None:
        if 0 <= index < len(self.items):
            item = self.items.pop(index)
            self.save()
            return item
        return None

    def upcoming(self, limit: int = 5) -> list[QueueItem]:
        return self.items[:limit]

    def save(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps({"history": self.history}, ensure_ascii=False), "utf-8"
            )
        except OSError:
            pass


def resolve_ffmpeg() -> str:
    """Use a system ffmpeg when there is one, otherwise the static binary that
    ships inside the pip package imageio-ffmpeg. This keeps the deploy working
    on hosts where ffmpeg is not preinstalled."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        pass
    for candidate in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    return "ffmpeg"


# --------------------------------------------------------------------------
# audio stream
# --------------------------------------------------------------------------


class AudioStream:
    """Plays the queue through one ffmpeg process per track and fans the
    MP3 bytes out to every connected listener."""

    def __init__(self, library: Library, queue: PlayQueue, config: Config):
        self.library = library
        self.queue = queue
        self.config = config
        self.ffmpeg = resolve_ffmpeg()
        self.clients: set[asyncio.Queue] = set()
        self.current: Track | None = None
        self.current_requested_by = ""
        self.started_at = 0.0
        self.paused = False
        self.room_occupied = True
        self.last_occupied_at = time.time()
        self.on_track: Callable[[Track, str], None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._generation = 0
        self._prebuf = bytearray()
        self._prebuf_max = 64 * 1024
        self._task: asyncio.Task | None = None
        self._started = asyncio.Event()

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._player_loop(), name="player")

    def set_room_occupied(self, occupied: bool) -> None:
        self.room_occupied = occupied
        if occupied:
            self.last_occupied_at = time.time()

    def _should_push(self) -> bool:
        """Pushing to an outside Icecast server costs upload bandwidth, so only
        do it while someone is in the room, plus a short grace period."""
        if not self.config.icecast_url:
            return True
        if self.room_occupied:
            return True
        return (time.time() - self.last_occupied_at) < self.config.idle_grace_seconds

    async def _player_loop(self) -> None:
        while True:
            if self.paused:
                await asyncio.sleep(1)
                continue
            if not self._should_push():
                if self._proc is not None:
                    self._kill()
                self.current = None
                await asyncio.sleep(2)
                continue
            if not self.library.tracks:
                await self._play_silence()
                continue
            item = self.queue.pop_next()
            track = item.track if item else self.library.random_track()
            requested_by = item.requested_by if item else ""
            if track is None:
                await asyncio.sleep(1)
                continue
            await self._play(track, requested_by)
            await asyncio.sleep(0.2)

    async def _play_silence(self) -> None:
        """Keep the stream alive and valid while the library is empty, so the
        room radio stays connected instead of dropping."""
        cmd = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-re",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            "5",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "48k",
            "-ar",
            "44100",
            "-ac",
            str(self.config.channels),
            "-f",
            "mp3",
            "pipe:1",
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
        except (FileNotFoundError, OSError):
            await asyncio.sleep(3)
            return
        self._proc = proc
        assert proc.stdout is not None
        try:
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                self._broadcast(chunk)
        except asyncio.CancelledError:
            proc.kill()
            raise
        finally:
            if self._proc is proc:
                self._proc = None

    async def _play(self, track: Track, requested_by: str) -> None:
        generation = self._generation
        self.current = track
        self.current_requested_by = requested_by
        self.started_at = time.time()
        self._prebuf.clear()
        self._started.set()
        if self.on_track:
            try:
                self.on_track(track, requested_by)
            except Exception:
                pass

        reconnect = (
            ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
            if track.source.lower().startswith(("http://", "https://"))
            else []
        )
        cmd = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-re",
            *reconnect,
            "-i",
            track.source,
            "-vn",
            "-c:a",
            "libmp3lame",
            "-b:a",
            f"{self.config.bitrate}k",
            "-ar",
            "44100",
            "-ac",
            str(self.config.channels),
            "-f",
            "mp3",
        ]
        if self.config.icecast_url:
            cmd.append(self.config.icecast_url)
            stdout = asyncio.subprocess.DEVNULL
        else:
            cmd.append("pipe:1")
            stdout = asyncio.subprocess.PIPE

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=stdout, stderr=asyncio.subprocess.DEVNULL
            )
        except (FileNotFoundError, OSError) as exc:
            print(f"[stream] cannot start ffmpeg: {exc}")
            await asyncio.sleep(3)
            return
        self._proc = proc

        # A skip or stop may have landed while ffmpeg was starting.
        if generation != self._generation or self.paused:
            proc.kill()
            await proc.wait()
            if self._proc is proc:
                self._proc = None
            return

        try:
            if self.config.icecast_url:
                await proc.wait()
                return
            assert proc.stdout is not None
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                self._remember(chunk)
                self._broadcast(chunk)
        except asyncio.CancelledError:
            proc.kill()
            raise
        finally:
            if self._proc is proc:
                self._proc = None

    # -- controls ----------------------------------------------------------

    def skip(self) -> bool:
        self._generation += 1
        return self._kill()

    def stop(self) -> int:
        self._generation += 1
        cleared = self.queue.clear()
        self.paused = True
        self._kill()
        self.current = None
        return cleared

    def resume(self) -> None:
        self.paused = False

    async def shutdown(self) -> None:
        self._generation += 1
        self.paused = True
        self._kill()
        self.close_listeners()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._proc = None

    def _kill(self) -> bool:
        proc = self._proc
        if proc and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                return False
            return True
        return False

    # -- fanout ------------------------------------------------------------

    def _remember(self, chunk: bytes) -> None:
        self._prebuf.extend(chunk)
        if len(self._prebuf) > self._prebuf_max:
            del self._prebuf[: len(self._prebuf) - self._prebuf_max]

    def _broadcast(self, chunk: bytes) -> None:
        for client in list(self.clients):
            try:
                client.put_nowait(chunk)
            except asyncio.QueueFull:
                self.clients.discard(client)
                try:
                    client.put_nowait(None)
                except asyncio.QueueFull:
                    pass

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=400)
        self.clients.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self.clients.discard(queue)

    def close_listeners(self) -> None:
        for client in list(self.clients):
            self.clients.discard(client)
            try:
                client.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def snapshot(self) -> bytes:
        return bytes(self._prebuf)

    def now_playing(self) -> dict:
        return {
            "title": self.current.title if self.current else None,
            "requested_by": self.current_requested_by or None,
            "started_seconds_ago": (
                round(time.time() - self.started_at) if self.started_at else None
            ),
            "listeners": len(self.clients),
            "queue": [item.track.title for item in self.queue.upcoming(10)],
            "paused": self.paused,
        }


# --------------------------------------------------------------------------
# web endpoints
# --------------------------------------------------------------------------


def make_app(stream: AudioStream, config: Config, bot_state: dict) -> web.Application:
    app = web.Application()

    async def stream_handler(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "audio/mpeg",
                "Cache-Control": "no-cache, no-store",
                "Pragma": "no-cache",
                "icy-name": "Instinct Radio",
                "icy-br": str(config.bitrate),
                "icy-genre": "Various",
                "Access-Control-Allow-Origin": "*",
            },
        )
        if request.method == "HEAD":
            return response
        if len(stream.clients) >= config.max_listeners:
            return web.Response(
                status=503, text="stream is full, try again later", content_type="text/plain"
            )
        # Live audio has no length. Send raw bytes, no chunked transfer
        # encoding, and end the body when the connection closes: that is how
        # an Icecast stream looks to the player, and it is the shape the
        # Highrise radio handles best.
        response._length_check = False
        response.force_close()
        await response.prepare(request)
        client = stream.subscribe()
        try:
            prebuf = stream.snapshot()
            if prebuf:
                await response.write(prebuf)
            while True:
                try:
                    chunk = await asyncio.wait_for(client.get(), timeout=15)
                except asyncio.TimeoutError:
                    transport = request.transport
                    if transport is None or transport.is_closing():
                        break
                    continue
                if chunk is None:
                    break
                await response.write(chunk)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            stream.unsubscribe(client)
        return response

    async def pls_handler(request: web.Request) -> web.Response:
        base = config.public_url or str(request.url.origin())
        body = (
            "[playlist]\n"
            "NumberOfEntries=1\n"
            f"File1={base}/stream.mp3\n"
            f"Title1=Instinct Radio\n"
            "Length1=-1\n"
            "Version=2\n"
        )
        return web.Response(text=body, content_type="audio/x-scpls")

    async def np_handler(request: web.Request) -> web.Response:
        data = stream.now_playing()
        data["bot_connected"] = bot_state.get("connected", False)
        return web.json_response(data)

    async def health_handler(request: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def index_handler(request: web.Request) -> web.Response:
        base = config.public_url or str(request.url.origin())
        np = stream.now_playing()
        title = np["title"] or "لا شيء شغال دلوقتي"
        library_count = len(stream.library.tracks)
        page = f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Instinct Radio</title>
<style>body{{font-family:system-ui,sans-serif;background:#111;color:#eee;
margin:0;display:grid;place-items:center;min-height:100vh}}
.card{{background:#1c1c1c;padding:28px;border-radius:18px;max-width:520px;width:90%}}
h1{{font-size:20px;margin:0 0 4px}}p{{color:#aaa;margin:6px 0}}
code{{background:#000;padding:2px 6px;border-radius:6px;font-size:13px;direction:ltr;
display:inline-block;word-break:break-all}}audio{{width:100%;margin-top:16px}}</style>
</head><body><div class="card">
<h1>🎵 Instinct Radio</h1>
<p>شغال دلوقتي: <b>{title}</b></p>
<p>عدد الأغاني في المكتبة: {library_count}</p>
<audio controls autoplay src="/stream.mp3"></audio>
<p>لينك الراديو للروم:</p>
<code>{base}/radio.pls</code>
</div></body></html>"""
        return web.Response(text=page, content_type="text/html")

    app.router.add_get("/", index_handler)
    app.router.add_route("*", "/stream.mp3", stream_handler)
    app.router.add_route("*", "/stream", stream_handler)
    app.router.add_get("/radio.pls", pls_handler)
    app.router.add_get("/np", np_handler)
    app.router.add_get("/health", health_handler)
    return app


# --------------------------------------------------------------------------
# bot
# --------------------------------------------------------------------------


class ChatOut:
    """Serialises bot messages so we never spam the room faster than the
    Highrise API likes."""

    def __init__(self, interval: float = 1.5, max_pending: int = 20):
        self.interval = interval
        self.max_pending = max_pending
        self.pending: list[str] = []
        self._task: asyncio.Task | None = None
        self._bot: BaseBot | None = None

    def attach(self, bot: BaseBot) -> None:
        self._bot = bot

    def say(self, text: str) -> None:
        self.pending.append(text)
        if len(self.pending) > self.max_pending:
            self.pending.pop(0)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        while self.pending:
            text = self.pending.pop(0)
            if not self._bot or not getattr(self._bot, "highrise", None):
                continue
            try:
                await self._bot.highrise.chat(text)
            except Exception as exc:  # noqa: BLE001 - never kill the loop
                print(f"[chat] send failed: {exc}")
            await asyncio.sleep(self.interval)


class MusicBot(BaseBot):
    def __init__(self, stream: AudioStream, config: Config, bot_state: dict):
        self.stream = stream
        self.config = config
        self.out = ChatOut()
        self.bot_state = bot_state
        self.stream.on_track = self.announce_track
        self.out.attach(self)
        self._mods: set[str] = set()
        self.bot_id = ""
        self._occupancy_task: asyncio.Task | None = None

    async def on_start(self, session_metadata) -> None:
        self.bot_state["connected"] = True
        self.bot_id = getattr(session_metadata, "user_id", "")
        print(f"[bot] connected to room {self.config.room_id}")
        self.out.say("🎵 بوت الأغاني وصل. اطلب أغنية بـ !play <الاسم>")
        if self._occupancy_task is None or self._occupancy_task.done():
            self._occupancy_task = asyncio.create_task(self._watch_occupancy())

    async def _watch_occupancy(self) -> None:
        """Tell the stream whether anyone is listening in the room, so we only
        pay for upload while it matters."""
        while True:
            try:
                response = await self.highrise.get_room_users()
                users = getattr(response, "content", None)
                if isinstance(users, list):
                    others = [
                        user
                        for user, _pos in users
                        if getattr(user, "id", "") != self.bot_id
                    ]
                    self.stream.set_room_occupied(bool(others))
                    self.bot_state["occupants"] = len(others)
            except Exception as exc:  # noqa: BLE001
                print(f"[bot] occupancy check failed: {exc}")
            await asyncio.sleep(60)

    async def on_user_join(self, user: User, position) -> None:
        if not self.config.welcome:
            return
        try:
            await self.highrise.send_whisper(
                user.id, "اكتب !play <اسم الأغنية> تطلبها، و !queue تشوف الطابور 🎵"
            )
        except Exception:
            pass

    def announce_track(self, track: Track, requested_by: str) -> None:
        if not self.bot_state.get("connected"):
            return
        by = f" (طلبها {requested_by})" if requested_by else ""
        self.out.say(f"🎵 شغال دلوقتي: {track.title}{by}")

    # -- permissions -------------------------------------------------------

    async def is_admin(self, user: User) -> bool:
        if user.username.lower() in self.config.admins:
            return True
        if user.id in self._mods:
            return True
        try:
            perms = await self.highrise.get_room_privilege(user.id)
        except Exception:
            return False
        if isinstance(perms, bool) or perms is None:
            return False
        if getattr(perms, "moderator", False) or getattr(perms, "designer", False):
            self._mods.add(user.id)
            return True
        return False

    # -- commands ----------------------------------------------------------

    async def on_chat(self, user: User, message: str) -> None:
        text = message.strip()
        if not text.startswith("!"):
            return
        parts = text[1:].split(maxsplit=1)
        if not parts:
            return
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        try:
            if command in {"play", "p", "شغل", "طلب", "أغنية", "اغنيه"}:
                await self.cmd_play(user, argument)
            elif command in {"queue", "q", "قايمة", "قائمة", "طابور"}:
                await self.cmd_queue()
            elif command in {"np", "nowplaying", "شغال"}:
                await self.cmd_now_playing()
            elif command in {"radio", "راديو", "لينك"}:
                await self.cmd_radio()
            elif command in {"skip", "s", "next", "تخطي", "تخطى"}:
                await self.cmd_skip(user)
            elif command in {"stop", "pause", "وقف"}:
                await self.cmd_stop(user)
            elif command in {"reload", "تحديث"}:
                await self.cmd_reload(user)
            elif command in {"help", "commands", "مساعدة", "اوامر", "أوامر"}:
                for line in HELP_LINES:
                    self.out.say(line)
        except Exception as exc:  # noqa: BLE001
            print(f"[bot] command {command} failed: {exc}")

    async def cmd_play(self, user: User, query: str) -> None:
        if not query:
            self.out.say("اكتب اسم الأغنية بعد الأمر، مثال: !play amr diab")
            return
        matches = self.stream.library.search(query)
        if not matches:
            self.out.say(f"مفيش أغنية اسمها «{query}» في المكتبة. جرّب كلمة تانية.")
            return
        track = matches[0]
        position = self.stream.queue.add(track, requested_by=user.username)
        self.stream.resume()
        if self.stream.current is None:
            self.out.say(f"🎵 {track.title} — بدأت. (طلبها {user.username})")
        else:
            self.out.say(
                f"✅ اتضافت: {track.title} — رقم {position} في الطابور"
            )

    async def cmd_queue(self) -> None:
        upcoming = self.stream.queue.upcoming(5)
        if not upcoming:
            self.out.say("الطابور فاضي. اطلب بـ !play <اسم الأغنية>")
            return
        lines = [f"{index + 1}. {item.track.title}" for index, item in enumerate(upcoming)]
        self.out.say("🎶 اللي جاي: " + " | ".join(lines))

    async def cmd_now_playing(self) -> None:
        current = self.stream.current
        if not current:
            self.out.say("مفيش حاجة شغالة دلوقتي.")
            return
        minutes = max(0, round((time.time() - self.stream.started_at) / 60))
        by = (
            f" (طلبها {self.stream.current_requested_by})"
            if self.stream.current_requested_by
            else ""
        )
        self.out.say(f"🎵 {current.title}{by} — بقالها {minutes} دقيقة")

    async def cmd_reload(self, user: User) -> None:
        if not await self.is_admin(user):
            self.out.say("تحديث المكتبة للمشرفين بس.")
            return
        self.stream.library.refresh()
        self.out.say(f"🔄 المكتبة اتحدثت: {len(self.stream.library.tracks)} أغنية")

    async def cmd_radio(self) -> None:
        base = self.config.public_url
        if not base:
            self.out.say("لينك الراديو مش متظبط. (PUBLIC_URL)")
            return
        self.out.say(f"📻 لينك الراديو: {base}/radio.pls")

    async def cmd_skip(self, user: User) -> None:
        if not await self.is_admin(user):
            self.out.say("تخطي الأغاني للمشرفين بس.")
            return
        if self.stream.skip():
            self.out.say(f"⏭️ {user.username} خطّى الأغنية")
        else:
            self.out.say("مفيش حاجة شغالة عشان أخطيها.")

    async def cmd_stop(self, user: User) -> None:
        if not await self.is_admin(user):
            self.out.say("وقف الموسيقى للمشرفين بس.")
            return
        cleared = self.stream.stop()
        self.out.say(f"⏹️ وقفت الموسيقى، ومسحت {cleared} أغنية من الطابور.")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


async def serve(config: Config) -> None:
    library = Library(config.music_dir, config.songs)
    queue = PlayQueue(config.state_file)
    stream = AudioStream(library, queue, config)
    bot_state: dict = {"connected": False}

    app = make_app(stream, config, bot_state)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", config.port)
    await site.start()
    print(f"[web] listening on :{config.port} — stream at /stream.mp3")
    print(f"[library] {len(library.tracks)} track(s) in {config.music_dir}")
    await stream.start()

    try:
        if config.token and config.room_id:
            bot = MusicBot(stream, config, bot_state)
            await run_bots([BotDefinition(bot, config.room_id, config.token)])
        else:
            print("[bot] HIGHRISE_TOKEN / ROOM_ID not set — stream only")
            await asyncio.Event().wait()
    finally:
        await stream.shutdown()
        await runner.cleanup()


def main() -> None:
    try:
        asyncio.run(serve(Config.from_env()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
