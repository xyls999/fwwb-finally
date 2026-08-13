# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Local side sync client.
放在本地项目根目录运行，将 agent_diy / agent_ppo / conf 同步到网页 IDE。

Run example:
运行示例：
    python local_sync_client.py
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen


SKIP_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    ".venv",
    "venv",
    "ckpt",
    "log",
    "logs",
    "outputs",
    "runs",
}

SKIP_SUFFIXES = {
    ".ckpt",
    ".pkl",
    ".pt",
    ".pth",
    ".pyc",
}
SYNC_DIR_NAMES = ("agent_diy", "agent_ppo", "conf")
GET_UPLOAD_CHUNK_SIZE = 4096
# The live IDE probe currently reaches the sync server through this route.
# Other routes are retained as fallbacks because Tencent changes the public
# forwarding prefix between IDE sessions.
DEFAULT_SYNC_URL = "https://tencentarena.com/p5/ide/18005/proxy/8765"
DEFAULT_SYNC_URLS = (
    DEFAULT_SYNC_URL,
    "https://tencentarena.com/p/common/competition/ide/516/8606/18005/proxy/8765",
    "https://tencentarena.com/p/v5/ide/516/8606/18005/proxy/8765",
    "https://tencentarena.com/p/v5/ide/18005/proxy/8765",
)
DEFAULT_SYNC_TOKEN = "fwwb-new-codex-sync-20260512-5a7f58a98ddf4e9c9b4c9e1b6a2d8f41"
DEFAULT_COOKIE_FILE = Path.home() / ".fwwb_ide_proxy_cookie"
DEFAULT_PROXY_COOKIE_NAME = "kaiwu-token"
PROXY_COOKIE_NAME_ALIASES = ("kaiwu-token", "kaiwu_token")

# Paste your Tencent Arena Cookie here if terminal paste is inconvenient.
# 如果终端里不好粘贴 Cookie，就把完整 Cookie 或 kaiwu-token 的值填到这里。
# Example / 示例：
# USER_PROXY_COOKIE = "你的 kaiwu-token Cookie Value"
# USER_PROXY_COOKIE = "kaiwu-token=..."
# USER_PROXY_COOKIE = "DXUSS=...; Hm_lvt_xxx=...; kaiwu-token=...; select_lang=zh"
USER_PROXY_COOKIE = "eyJhbGciOiJIUzUxMiIsInR5cCI6IkpXVCJ9.eyJleHAiOjE3ODYyODk2NTYuMDU4NDY0LCJpYXQiOjE3ODU2ODQ4NTYuMDU4NDY0LCJpc3MiOiJrYWl3dSIsImN1c3RvbSI6NDQzOTN9.pjLDdxU2bdC7nKHdvXkFgPVkARaNoojsFnejSQR_gCGXFLFi7AaOvvX0ZqD1yIM2HAAZoAexZZq6s2kCfX5hSw"


class TencentProxyAuthError(RuntimeError):
    """Raised when Tencent proxy rejects browser session Cookie."""


class SyncEndpointError(RuntimeError):
    """Raised when a URL is a web page or invalid proxy route."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def should_skip(path: Path, root: Path, max_bytes: int) -> bool:
    rel = path.relative_to(root)
    if any(part in SKIP_DIR_NAMES for part in rel.parts):
        return True
    if path.name.endswith(".sync-tmp"):
        return True
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    try:
        return path.stat().st_size > max_bytes
    except OSError:
        return True


def is_in_sync_scope(rel_path: str) -> bool:
    first_part = rel_path.replace("\\", "/").split("/", 1)[0]
    return first_part in SYNC_DIR_NAMES


def resolve_sync_root(
    raw_root: str | None,
    *,
    script_path: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Resolve a root containing every required sync directory.

    An explicit ``--root`` is authoritative but validated.  Without it, search
    upward from both the process working directory and this script, allowing
    VS Code's "Run Python File" action to work even when the client lives in
    ``conf/`` and the terminal is currently elsewhere.
    """
    working_directory = (cwd or Path.cwd()).expanduser().resolve()

    def validate(candidate: Path) -> Path:
        resolved = candidate.expanduser().resolve()
        missing = [name for name in SYNC_DIR_NAMES if not (resolved / name).is_dir()]
        if missing:
            raise ValueError(
                f"sync root {resolved} is missing required directories: "
                + ", ".join(missing)
            )
        return resolved

    if raw_root is not None:
        explicit = Path(raw_root)
        if not explicit.is_absolute():
            explicit = working_directory / explicit
        return validate(explicit)

    script = (script_path or Path(__file__)).expanduser().resolve()
    starts = (working_directory, script.parent)
    searched: list[Path] = []
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in searched:
                continue
            searched.append(candidate)
            if all((candidate / name).is_dir() for name in SYNC_DIR_NAMES):
                return candidate.resolve()

    locations = ", ".join(str(path) for path in searched)
    raise ValueError(
        "could not auto-detect a sync root containing "
        f"{', '.join(SYNC_DIR_NAMES)}; searched: {locations}"
    )


def collect_local_files(root: Path, max_bytes: int) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for dir_name in SYNC_DIR_NAMES:
        sync_root = root / dir_name
        if not sync_root.exists():
            print(f"skip missing sync dir: {dir_name}", file=sys.stderr)
            continue
        for path in sync_root.rglob("*"):
            if not path.is_file() or should_skip(path, root, max_bytes):
                continue
            rel = path.relative_to(root).as_posix()
            data = path.read_bytes()
            stat = path.stat()
            files[rel] = {
                "path": path,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "sha256": sha256_bytes(data),
                "data": data,
            }
    return files


class SyncClient:
    def __init__(self, base_url: str, token: str, timeout: int, proxy_cookie: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.proxy_cookie = proxy_cookie

    def get(self, endpoint: str, **params: str) -> dict[str, Any]:
        params["sync_token"] = self.token
        suffix = f"?{urlencode(params)}" if params else ""
        req = Request(f"{self.base_url}{endpoint}{suffix}")
        req.add_header("X-Sync-Token", self.token)
        if self.proxy_cookie:
            req.add_header("Cookie", self.proxy_cookie)
        return self._open(req)

    def post(self, endpoint: str, payload: dict[str, Any], expect_json: bool = True) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = Request(f"{self.base_url}{endpoint}?sync_token={self.token}", data=body, method="POST")
        req.add_header("X-Sync-Token", self.token)
        req.add_header("Content-Type", "application/json; charset=utf-8")
        if self.proxy_cookie:
            req.add_header("Cookie", self.proxy_cookie)
        return self._open(req, expect_json=expect_json)

    def upload_file_get(self, rel_path: str, data: bytes, mtime: float) -> dict[str, Any]:
        self.get("/write_begin", path=rel_path)
        for offset in range(0, len(data), GET_UPLOAD_CHUNK_SIZE):
            chunk = data[offset : offset + GET_UPLOAD_CHUNK_SIZE]
            encoded = base64.urlsafe_b64encode(chunk).decode("ascii")
            self.get("/write_chunk", path=rel_path, data=encoded)
        result = self.get("/write_finish", path=rel_path, mtime=str(mtime))
        expected_sha256 = sha256_bytes(data)
        if result.get("ok") and result.get("sha256") == expected_sha256:
            return result

        # Tencent's forwarding proxy can occasionally return HTTP 200 with an
        # empty body even though write_finish reached the IDE server.  Preserve
        # end-to-end integrity by reading the remote file and comparing SHA-256
        # instead of treating either the empty response or the upload log as
        # proof of success.
        verification: dict[str, Any] = {}
        for delay in (0.0, 0.25, 0.75, 2.0, 4.0):
            if delay:
                time.sleep(delay)
            try:
                verification = self.get("/read", path=rel_path)
            except RuntimeError as exc:
                verification = {"ok": False, "error": str(exc)}
            if verification.get("sha256") == expected_sha256:
                return {
                    "ok": True,
                    "path": rel_path,
                    "bytes": len(data),
                    "sha256": expected_sha256,
                    "verified_by": "remote_read",
                }

        return {
            "ok": False,
            "path": rel_path,
            "expected_sha256": expected_sha256,
            "write_finish": result,
            "remote_verification": verification,
        }

    def _open(self, req: Request, expect_json: bool = True) -> dict[str, Any]:
        try:
            with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - user-provided sync URL.
                raw = resp.read()
                if not raw:
                    return {"ok": True, "empty_response": True, "status": resp.status}
                text = raw.decode("utf-8", errors="replace")
                if not expect_json:
                    return {"ok": True, "status": resp.status, "response_bytes": len(raw)}
                try:
                    return json.loads(text)
                except json.JSONDecodeError as exc:
                    content_type = resp.headers.get("Content-Type", "")
                    preview = text[:500].replace("\r", "\\r").replace("\n", "\\n")
                    if (
                        "text/html" in content_type.lower()
                        or text.lstrip().lower().startswith("<!doctype html")
                    ):
                        raise SyncEndpointError(
                            "IDE sync URL returned the Tencent web IDE HTML page "
                            "instead of JSON. This URL is not reaching the proxy "
                            f"server: {req.full_url}\n"
                            "The remote IDE terminal must run "
                            "python3 ide_sync_server.py --root .; another proxy "
                            "route will be tried automatically."
                        ) from exc
                    raise RuntimeError(
                        "server returned non-JSON response.\n"
                        f"status={resp.status}, content_type={content_type}, preview={preview!r}"
                    ) from exc
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401 and "TOKEN_NOT_VALID" in detail:
                raise TencentProxyAuthError(
                    "Tencent proxy rejected the request before it reached the IDE sync server.\n"
                    "腾讯代理在转发前拒绝了请求，需要浏览器登录态/cookie；这不是 IDE_SYNC_TOKEN 的问题。\n"
                    "解决办法：首次运行时直接执行 python local_sync_client.py，然后按提示粘贴 Cookie 或 kaiwu_token 值。\n"
                    "脚本会自动缓存，后续直接一键运行即可。"
                ) from exc
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(
                "server unreachable: "
                f"{exc}\n\n"
                "请检查：\n"
                "1. 网页 IDE 终端里是否已经启动：python3 ide_sync_server.py --root .\n"
                "2. 服务端是否显示监听 http://0.0.0.0:8765。\n"
                "3. 浏览器是否能打开固定地址：https://tencentarena.com/p/common/competition/ide/516/8606/18005/proxy/8765/health。"
            ) from exc


def normalize_base_url(raw_url: str) -> str:
    url = raw_url.strip()
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    endpoint_names = {"/health", "/manifest", "/read", "/write", "/delete"}
    for endpoint in endpoint_names:
        if path.endswith(endpoint):
            path = path[: -len(endpoint)].rstrip("/")
            break
    # The URL copied from the browser is the IDE page, while the sync server
    # is exposed below that page through the fixed port proxy.
    path_parts = tuple(part for part in path.split("/") if part)
    if "ide" in path_parts and "/proxy/" not in path:
        path = f"{path}/proxy/8765"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", "")).rstrip("/")


def normalize_cookie_input(raw_cookie: str, cookie_name: str) -> str:
    cookie = raw_cookie.strip()
    if cookie.lower().startswith("cookie:"):
        cookie = cookie.split(":", 1)[1].strip()
    cookie = cookie.strip().strip('"').strip("'")

    # Full Cookie header / 完整 Cookie 头：原样使用。
    if ";" in cookie:
        return cookie

    # Single name=value / 单个 name=value：名字像正常 Cookie 名时原样使用。
    if "=" in cookie:
        name, value = cookie.split("=", 1)
        name = name.strip()
        value = value.strip()
        if name in PROXY_COOKIE_NAME_ALIASES or (name and "." not in name and len(name) <= 80):
            return f"{name}={value}"

    # Bare value / 只有 value：同时带两种常见名字，兼容 kaiwu-token / kaiwu_token。
    names = tuple(dict.fromkeys((cookie_name, *PROXY_COOKIE_NAME_ALIASES)))
    return "; ".join(f"{name}={cookie}" for name in names)


def cookie_summary(cookie: str) -> str:
    parts = [part.strip() for part in cookie.split(";") if part.strip()]
    names = [part.split("=", 1)[0].strip() for part in parts if "=" in part]
    digest = hashlib.sha256(cookie.encode("utf-8")).hexdigest()[:12]
    if not names:
        return f"cookie_parts=0, length={len(cookie)}, sha256={digest}"
    preview = ", ".join(names[:5])
    if len(names) > 5:
        preview += f", ...(+{len(names) - 5})"
    return f"cookie_names=[{preview}], length={len(cookie)}, sha256={digest}"


def print_cookie_feedback(source: str, cookie: str, cookie_file: Path | None = None) -> None:
    print(f"Cookie loaded from {source}: {cookie_summary(cookie)}")
    if cookie_file is not None:
        print(f"Cookie cache file: {cookie_file}")


def load_proxy_cookie(
    proxy_cookie: str,
    cookie_file: Path,
    cookie_name: str,
    no_save_cookie: bool,
    no_cookie_prompt: bool,
) -> str:
    if proxy_cookie.strip():
        cookie = normalize_cookie_input(proxy_cookie, cookie_name)
        print_cookie_feedback("argument/env", cookie)
        return cookie

    if cookie_file.exists():
        cached_cookie = cookie_file.read_text(encoding="utf-8").strip()
        if cached_cookie:
            cookie = normalize_cookie_input(cached_cookie, cookie_name)
            print_cookie_feedback("cache", cookie, cookie_file)
            return cookie

    if no_cookie_prompt:
        return ""

    print("需要腾讯网页 IDE 的代理 Cookie。")
    print("你可以粘贴完整 Cookie，也可以只粘贴 kaiwu_token 的 Cookie Value。")
    print("浏览器 DevTools -> Application/Cookies 或 Network/Request Headers 都可以复制。")
    cookie = normalize_cookie_input(getpass.getpass("Paste Cookie or kaiwu_token value here, input is hidden: "), cookie_name)
    print_cookie_feedback("prompt", cookie)
    if cookie and not no_save_cookie:
        cookie_file.parent.mkdir(parents=True, exist_ok=True)
        cookie_file.write_text(cookie, encoding="utf-8")
        print(f"Cookie saved to: {cookie_file}")
    return cookie


def sync_files(
    client: SyncClient,
    root: Path,
    max_bytes: int,
    delete_remote: bool,
    dry_run: bool,
    skip_unchanged: bool,
) -> None:
    health = client.get("/health")
    if not health.get("root"):
        platform_message = health.get("msg") or health.get("message") or "invalid health response"
        if "WEBIDE" in json.dumps(health, ensure_ascii=False).upper():
            raise SyncEndpointError(
                "Tencent proxy rejected this IDE route: "
                f"{platform_message}. Another proxy route will be tried automatically."
            )
        raise RuntimeError(
            f"IDE health check failed: {platform_message}. "
            "Refresh the Web IDE session and update IDE_SYNC_URL if its URL changed."
        )
    print(f"remote root: {health.get('root')}")

    local_files = collect_local_files(root, max_bytes)
    remote_files_all = client.get("/manifest").get("files", {}) if (skip_unchanged or delete_remote) else {}
    remote_files = {rel: meta for rel, meta in remote_files_all.items() if is_in_sync_scope(rel)}

    # The competition IDE exposes the three project directories as mounted
    # paths.  Some server/Python combinations do not traverse those mounts in
    # Path.rglob(), so /manifest can be empty even when the files exist.  Recover
    # skip-unchanged semantics with exact-path reads; an unreadable/missing file
    # is simply left out and will be uploaded normally.
    if skip_unchanged and local_files and not remote_files:
        print("remote manifest is empty; checking exact remote file hashes")
        for rel in sorted(local_files):
            try:
                remote_item = client.get("/read", path=rel)
            except RuntimeError:
                continue
            if remote_item.get("sha256"):
                remote_files[rel] = {"sha256": remote_item["sha256"]}

    local_paths = set(local_files)
    remote_paths = set(remote_files)

    if skip_unchanged:
        changed = [
            rel
            for rel, item in local_files.items()
            if rel not in remote_files or remote_files[rel].get("sha256") != item["sha256"]
        ]
    else:
        changed = sorted(local_files)
    delete_paths = sorted(remote_paths - local_paths) if delete_remote else []

    print(f"sync dirs: {', '.join(SYNC_DIR_NAMES)}")
    print(f"local files: {len(local_files)}")
    print(f"files to overwrite: {len(changed)}")
    print(f"remote delete candidates: {len(delete_paths)}")
    if dry_run:
        for rel in changed[:20]:
            print(f"  upload: {rel}")
        for rel in delete_paths[:20]:
            print(f"  delete: {rel}")
        return

    started = time.time()
    uploaded_bytes = 0
    for index, rel in enumerate(changed, start=1):
        item = local_files[rel]
        data = item["data"]
        result = client.upload_file_get(rel, data, item["mtime"])
        if not result.get("ok") or result.get("sha256") != item["sha256"]:
            raise RuntimeError(f"failed to upload {rel}: {result}")
        uploaded_bytes += len(data)
        if index == 1 or index % 20 == 0 or index == len(changed):
            print(f"uploaded {index}/{len(changed)} files, {uploaded_bytes / 1024:.1f} KiB")

    if delete_paths:
        result = client.post("/delete", {"paths": delete_paths})
        print(f"deleted remote files: {len(result.get('deleted', []))}")

    print(f"sync complete in {time.time() - started:.1f}s")


def main() -> int:
    # Windows PowerShell may still expose a GBK stream even when project file
    # names contain Unicode characters. Logging must never abort a sync.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")

    parser = argparse.ArgumentParser(description="Sync this local directory to the IDE sync server.")
    parser.add_argument(
        "--url",
        default=os.environ.get("IDE_SYNC_URL"),
        help="IDE forwarded URL; omitted means try known Tencent proxy routes",
    )
    parser.add_argument("--token", default=os.environ.get("IDE_SYNC_TOKEN", DEFAULT_SYNC_TOKEN), help="Shared sync token")
    parser.add_argument("--proxy-cookie", default=os.environ.get("IDE_PROXY_COOKIE", ""), help="Tencent proxy Cookie")
    parser.add_argument(
        "--proxy-cookie-name",
        default=os.environ.get("IDE_PROXY_COOKIE_NAME", DEFAULT_PROXY_COOKIE_NAME),
        help="Cookie name used when only the value is pasted",
    )
    parser.add_argument("--cookie-file", default=str(DEFAULT_COOKIE_FILE), help="Cached Tencent proxy Cookie file")
    parser.add_argument("--no-save-cookie", action="store_true", help="Do not save pasted Cookie")
    parser.add_argument("--clear-cookie", action="store_true", help="Delete cached Cookie and exit")
    parser.add_argument("--no-cookie-prompt", action="store_true", help="Do not prompt for Cookie when missing")
    parser.add_argument(
        "--root",
        default=None,
        help="Local project root (auto-detected from cwd/script when omitted)",
    )
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--max-bytes", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--delete", action="store_true", help="Delete remote files absent locally")
    parser.add_argument("--skip-unchanged", action="store_true", help="Compare remote hashes and upload changed files only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.token:
        print("missing token: pass --token or set IDE_SYNC_TOKEN", file=sys.stderr)
        return 2

    cookie_file = Path(args.cookie_file).expanduser()
    if args.clear_cookie:
        if cookie_file.exists():
            cookie_file.unlink()
            print(f"Deleted cached Cookie: {cookie_file}")
        else:
            print(f"No cached Cookie found: {cookie_file}")
        if USER_PROXY_COOKIE.strip():
            print("Note: USER_PROXY_COOKIE is set in code; --clear-cookie does not modify source code.")
        return 0

    try:
        root = resolve_sync_root(args.root)
    except ValueError as exc:
        print(f"invalid sync root: {exc}", file=sys.stderr)
        return 2
    print(f"local root: {root}")
    proxy_cookie = load_proxy_cookie(
        args.proxy_cookie or USER_PROXY_COOKIE,
        cookie_file,
        args.proxy_cookie_name,
        args.no_save_cookie,
        args.no_cookie_prompt,
    )
    try:
        requested_url = args.url.strip() if args.url else ""
        raw_candidate_urls = (requested_url, *DEFAULT_SYNC_URLS) if requested_url else DEFAULT_SYNC_URLS
        candidate_urls = tuple(dict.fromkeys(normalize_base_url(url) for url in raw_candidate_urls))
        last_endpoint_error: SyncEndpointError | None = None
        for index, candidate_url in enumerate(candidate_urls):
            normalized_url = candidate_url
            print(f"sync endpoint: {normalized_url}")
            client = SyncClient(normalized_url, args.token, args.timeout, proxy_cookie)
            try:
                sync_files(
                    client,
                    root,
                    args.max_bytes,
                    args.delete,
                    args.dry_run,
                    args.skip_unchanged,
                )
                return 0
            except SyncEndpointError as exc:
                last_endpoint_error = exc
                if index + 1 < len(candidate_urls):
                    print(f"endpoint unavailable, trying next route: {exc}", file=sys.stderr)
                    continue
                raise last_endpoint_error
    except TencentProxyAuthError as exc:
        print(str(exc), file=sys.stderr)
        if cookie_file.exists():
            cookie_file.unlink()
            print(f"Cached Cookie was rejected and has been deleted: {cookie_file}", file=sys.stderr)
        print("请重新运行脚本并粘贴新的 Cookie。", file=sys.stderr)
        return 1
    except SyncEndpointError as exc:
        print(str(exc), file=sys.stderr)
        print(
            "All known IDE proxy routes failed. Confirm the IDE terminal is running "
            "ide_sync_server.py and refresh the Web IDE page if its public route changed.",
            file=sys.stderr,
        )
        return 1
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
