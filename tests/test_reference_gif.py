"""Exercise the public image tool and commands with a fake AstrBot and Images API."""

import ast
import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image as PillowImage


SOURCE = Path(__file__).resolve().parents[1] / "main.py"
API = "https://images.example.invalid/v1"
PROMPT = "Make the subject wave while preserving the reference design."
GIF_SETTINGS = {"output_format": "gif", "size": "512x512", "frame_count": 4, "frame_duration_ms": 120}


def image_bytes(format_name, *, frames=4, duration=120):
    """Generate tiny synthetic fixtures; no artwork or external data goes in Git."""
    out = BytesIO()
    if format_name == "PNG":
        PillowImage.new("RGB", (32, 32), "navy").save(out, format="PNG")
    else:
        images = [PillowImage.new("RGB", (512, 512), (frame * 48, 100, 180)) for frame in range(frames)]
        images[0].save(out, format="GIF", save_all=True, append_images=images[1:], duration=duration, loop=0)
    return out.getvalue()


class Plain:
    def __init__(self, text):
        self.text = text


class Image:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def fromFileSystem(cls, path):
        return cls(path)

    async def convert_to_file_path(self):
        return str(self.path)


class Reply:
    def __init__(self, chain):
        self.chain = chain


class Star:
    def __init__(self, context):
        self.context = context


class Result(list):
    def stop_event(self):
        return self


def visible_text(value):
    if isinstance(value, Plain):
        return value.text
    if isinstance(value, (list, tuple)):
        return "\n".join(visible_text(item) for item in value)
    if hasattr(value, "nodes"):
        return visible_text([node.content for node in value.nodes])
    return ""


class Event:
    def __init__(self, text="把这张做成动图", messages=()):
        self.message_str = text
        self.message_obj = SimpleNamespace(message_id="test-message")
        self.unified_msg_origin = "test:FriendMessage:user"
        self.messages = list(messages)
        self.sent = []
        self.delivered = asyncio.Event()

    def get_message_type(self):
        return "private"

    def get_messages(self):
        return self.messages

    def get_sender_id(self):
        return "user"

    def get_self_id(self):
        return "bot"

    def get_platform_id(self):
        return "test"

    def get_session_id(self):
        return "user"

    def get_group_id(self):
        return ""

    def get_message_str(self):
        return self.message_str

    def plain_result(self, text):
        return Result([Plain(text)])

    def chain_result(self, chain):
        return Result(chain)

    async def send(self, message):
        self.sent.extend(message)
        self.delivered.set()

    def stop_event(self):
        pass


class Response:
    headers = {}
    charset = "utf-8"

    def __init__(self, raw, status):
        self.status = status
        if status >= 400:
            self.body = json.dumps({"error": {"message": "temporarily unavailable"}})
        else:
            self.body = json.dumps({"data": [{"b64_json": base64.b64encode(raw).decode()}]})
        self.content = SimpleNamespace(read=self.read)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return self.body

    async def read(self, limit):
        return self.body.encode()[:limit]


class ImagesAPI:
    ClientError = type("FakeClientError", (Exception,), {})
    ClientTimeout = SimpleNamespace

    class FormData:
        def __init__(self):
            self.fields = {}
            self.uploads = []

        def add_field(self, name, value, *, filename=None, content_type=None):
            if filename is None:
                self.fields[name] = value
            else:
                self.uploads.append((name, value, content_type))

    def __init__(self, raw, status=200):
        self.raw = raw
        self.status = status
        self.requests = []

    def ClientSession(self, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def post(self, url, *, data=None, json=None, **kwargs):
        fields = dict(json if data is None else data.fields)
        uploads = [] if data is None else [(name, file.read(), mime) for name, file, mime in data.uploads]
        self.requests.append((url, fields, uploads))
        return Response(self.raw, self.status)


def plugin_for(root, api, *, gif_enabled=True, retry_times=0):
    """Run the real plugin, omitting only framework imports and registration hooks."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("astrbot"))
        and not (isinstance(node, ast.Import) and any(alias.name == "aiohttp" for alias in node.names))
    ]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = [
                decorator for decorator in node.decorator_list
                if isinstance(decorator, ast.Name) and decorator.id in {"staticmethod", "classmethod"}
            ]

    async def quoted_images(event):
        return []

    namespace = {
        "__name__": "reference_gif_test_plugin", "aiohttp": api, "logger": Mock(),
        "filter": SimpleNamespace(CustomFilter=object), "Star": Star,
        "StarTools": SimpleNamespace(get_data_dir=lambda: root),
        "Image": Image, "Plain": Plain, "At": type("At", (), {}), "Reply": Reply,
        "Node": lambda **kwargs: SimpleNamespace(**kwargs), "Nodes": lambda nodes: SimpleNamespace(nodes=nodes),
        "MessageType": SimpleNamespace(GROUP_MESSAGE="group", FRIEND_MESSAGE="private"),
        "extract_quoted_message_images": quoted_images,
    }
    exec(compile(tree, str(SOURCE), "exec"), namespace)

    def get_provider(provider_id):
        return SimpleNamespace(
            provider_config={"enable": True, "type": "openai_chat_completion"},
            client=SimpleNamespace(base_url=API),
            get_current_key=lambda: "test-only",
            get_model=lambda: {"test-normal": "image-normal", "test-advanced": "image-advanced"}[provider_id],
        )

    config = {
        "api": {"normal_provider_id": "test-normal", "advanced_provider_id": "test-advanced"},
        "gif": {"enabled": gif_enabled},
        "prompt_enhance": {"enable": False},
        "prompt": {"translate_to_english": False},
        "plan": {"enable_model_planning": False},
        "runtime": {
            "llm_tool_foreground_wait_seconds": 5, "image_request_retry_times": retry_times,
            "cache_ttl_hours": 0, "max_cache_files": 0,
        },
    }
    context = SimpleNamespace(get_provider_by_id=get_provider)
    return namespace["GPTImage2Plugin"](context, config)


class ReferenceGifTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reference = image_bytes("PNG")
        self.reference_path = self.root / "reference.png"
        self.reference_path.write_bytes(self.reference)
        self.gif = image_bytes("GIF")

    def image_event(self, text="把这张做成动图", *, quote=True):
        image = Image(self.reference_path)
        return Event(text, [Reply([image])] if quote else [image])

    def assert_gif_edit(self, api, event, *, model="image-normal"):
        self.assertEqual(len(api.requests), 1)
        url, fields, uploads = api.requests[0]
        self.assertEqual(url, API + "/images/edits")
        self.assertEqual(uploads, [("image", self.reference, "image/png")])
        self.assertEqual(fields["model"], model)
        for key, value in GIF_SETTINGS.items():
            self.assertEqual(fields[key], str(value), key)
        self.assertFalse({"resolution", "stream", "output_compression", "mask"} & fields.keys())
        deliveries = [item.path for item in event.sent if isinstance(item, Image)]
        self.assertEqual(len(deliveries), 1)
        self.assertEqual(deliveries[0].suffix, ".gif")
        self.assertEqual(deliveries[0].read_bytes(), self.gif)

    async def test_tool_animates_the_quoted_image_with_requested_timing(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        event = self.image_event()
        await plugin.generate_image_with_gpt_image_2(
            event, PROMPT, use_reference_images=True, **GIF_SETTINGS,
        )
        self.assert_gif_edit(api, event)
        self.assertEqual(api.requests[0][1]["prompt"], PROMPT)

    async def test_tool_can_animate_an_attachment_instead_of_a_quote(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        event = self.image_event(quote=False)
        await plugin.generate_image_with_gpt_image_2(
            event, PROMPT, use_reference_images=True, **GIF_SETTINGS,
        )
        self.assert_gif_edit(api, event)

    async def test_edit_command_animates_the_quoted_image(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        event = self.image_event("/改图 让主体挥手 --format gif --size 512x512 --frames 4 --frame-ms 120")
        _ = [result async for result in plugin.edit_command(event)]
        await asyncio.wait_for(event.delivered.wait(), timeout=3)
        self.assert_gif_edit(api, event)

    async def test_plan_uses_the_advanced_model_and_previewed_timing_on_confirm(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        plugin.config["gif"].update(size="512x512", frame_count=4, frame_duration_ms=120)
        draft = self.image_event("/plan 让主体挥手 --format gif")
        preview = visible_text([result async for result in plugin.image2_plan(draft)])
        self.assertRegex(preview, r"4\s*帧")
        self.assertRegex(preview, r"120\s*(?:ms|毫秒)")
        self.assertEqual(api.requests, [], "Planning must not generate an image before confirmation")
        plugin.config["gif"].update(size="auto", frame_count=8, frame_duration_ms=200)
        confirm = Event("/plan confirm")
        _ = [result async for result in plugin.image2_plan(confirm)]
        await asyncio.wait_for(confirm.delivered.wait(), timeout=3)
        self.assert_gif_edit(api, confirm, model="image-advanced")

    async def test_missing_reference_never_falls_back_to_text_generation(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        event = Event(messages=[Reply([])])
        result = await plugin.generate_image_with_gpt_image_2(
            event, PROMPT, use_reference_images=True, **GIF_SETTINGS,
        )
        self.assertIn("没有找到", result)
        self.assertEqual(api.requests, [])
        self.assertEqual(event.sent, [])

    async def test_disabled_gif_does_not_submit_quoted_image(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api, gif_enabled=False)
        event = self.image_event()
        result = await plugin.generate_image_with_gpt_image_2(
            event, PROMPT, use_reference_images=True, **GIF_SETTINGS,
        )
        self.assertIn("GIF 功能未开启", result)
        self.assertEqual(api.requests, [])
        self.assertEqual(event.sent, [])

    async def test_explicit_text_to_gif_does_not_upload_quoted_image(self):
        api = ImagesAPI(self.gif)
        plugin = plugin_for(self.root, api)
        event = self.image_event()
        await plugin.generate_image_with_gpt_image_2(
            event, "A blue ball bounces.", use_reference_images=False, **GIF_SETTINGS,
        )
        self.assertEqual(len(api.requests), 1)
        url, fields, uploads = api.requests[0]
        self.assertEqual(url, API + "/images/generations")
        self.assertEqual(uploads, [])
        self.assertEqual(fields["frame_count"], 4)
        self.assertEqual(fields["frame_duration_ms"], 120)
        self.assertTrue(any(isinstance(item, Image) for item in event.sent))

    async def test_static_edit_does_not_send_gif_parameters(self):
        api = ImagesAPI(self.reference)
        plugin = plugin_for(self.root, api)
        event = self.image_event()
        await plugin.generate_image_with_gpt_image_2(event, PROMPT, use_reference_images=True)
        self.assertEqual(len(api.requests), 1)
        url, fields, uploads = api.requests[0]
        self.assertEqual(url, API + "/images/edits")
        self.assertEqual(uploads, [("image", self.reference, "image/png")])
        self.assertEqual(fields["output_format"], "png")
        self.assertFalse({"frame_count", "frame_duration_ms"} & fields.keys())
        self.assertTrue(any(isinstance(item, Image) and item.path.suffix == ".png" for item in event.sent))

    async def test_gif_never_retries_after_a_transient_server_error(self):
        for reference, endpoint in ((True, "/images/edits"), (False, "/images/generations")):
            with self.subTest(reference=reference):
                api = ImagesAPI(b"", status=503)
                plugin = plugin_for(self.root, api, retry_times=2)
                event = self.image_event() if reference else Event()
                result = await plugin.generate_image_with_gpt_image_2(
                    event, PROMPT, use_reference_images=reference, **GIF_SETTINGS,
                )
                self.assertIn("503", result)
                self.assertEqual([url for url, _, _ in api.requests], [API + endpoint])
                self.assertEqual(event.sent, [])

    async def test_gif_edit_rejects_static_output_and_mismatched_animation(self):
        responses = {
            "static": self.reference,
            "wrong frame count": image_bytes("GIF", frames=3),
            "wrong playback speed": image_bytes("GIF", duration=200),
        }
        for reason, raw in responses.items():
            with self.subTest(reason=reason):
                api = ImagesAPI(raw)
                plugin = plugin_for(self.root, api)
                event = self.image_event()
                result = await plugin.generate_image_with_gpt_image_2(
                    event, PROMPT, use_reference_images=True, **GIF_SETTINGS,
                )
                self.assertIn("GIF", result)
                self.assertEqual([url for url, _, _ in api.requests], [API + "/images/edits"])
                self.assertEqual(event.sent, [])
