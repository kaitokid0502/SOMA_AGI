"""Edge-safe sensors and sandboxed code execution."""

from __future__ import annotations

import ast
import html
import re
import subprocess
import sys
from typing import Tuple

import requests


class WebSensor:
    """Lightweight HTTP web fetcher replacing full Chrome browser overhead on edge devices."""

    def fetch_summary(self, query_or_url: str, timeout: float = 8.0) -> str:
        url = query_or_url if query_or_url.startswith(("http://", "https://")) else (
            f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query_or_url)}"
        )
        try:
            resp = requests.get(url, headers={"User-Agent": "SOMAEdge/0.1"}, timeout=timeout)
            resp.raise_for_status()
            text = re.sub(r"<script.*?>.*?</script>", " ", resp.text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            text = html.unescape(re.sub(r"\s+", " ", text)).strip()
            return text[:800]
        except Exception as exc:
            return f"[WebSensor unavailable: {exc}]"


class CodeSandbox:
    """Executes Python snippets in an isolated subprocess with AST validation and timeout."""

    BLOCKED_IMPORTS = {"ctypes", "subprocess", "socket", "shutil"}

    @classmethod
    def validate_ast(cls, code: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in cls.BLOCKED_IMPORTS:
                        return False, f"Blocked import: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in cls.BLOCKED_IMPORTS:
                    return False, f"Blocked import: {node.module}"
        return True, "OK"

    @classmethod
    def execute(cls, code: str, timeout_sec: float = 5.0) -> str:
        ok, msg = cls.validate_ast(code)
        if not ok:
            return f"[Sandbox Rejected] {msg}"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return f"[Sandbox Error] {proc.stderr.strip()[:400]}"
            return proc.stdout.strip()[:800] or "[Sandbox OK: no output]"
        except subprocess.TimeoutExpired:
            return f"[Sandbox Timeout] Execution exceeded {timeout_sec}s"
        except Exception as exc:
            return f"[Sandbox Failure] {exc}"
