"""The built-in tools. Replace or extend these with your own; each one is one typed function.

Every tool here has its own test file under tests/tools/, and tests/tools/test_coverage.py fails
if a registered tool has none.
"""

from __future__ import annotations

import ast
import operator
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import Field

from orchestrator.config import get_settings
from orchestrator.tools import mail, web
from orchestrator.tools.mail import SendEmailInput
from orchestrator.tools.registry import RiskLevel, ToolError, ToolInput, ToolRegistry
from orchestrator.tools.web import HttpGetInput

__all__ = ["HttpGetInput", "SendEmailInput", "default_registry", "register_builtin_tools"]

# --- input schemas -----------------------------------------------------------------------------


class CalculatorInput(ToolInput):
    expression: str = Field(
        description="Arithmetic expression, e.g. '(3 + 4) * 2 / 7'.", max_length=500
    )


class NowInput(ToolInput):
    pass


class ReadFileInput(ToolInput):
    path: str = Field(description="Path relative to the agent workspace.")


class WriteFileInput(ToolInput):
    path: str = Field(description="Path relative to the agent workspace.")
    content: str = Field(description="Full text to write. Overwrites the file.")


# --- calculator --------------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
# Results past this many bits (about 3,000 digits) are refused: `9 ** 9 ** 9` would otherwise
# keep a worker busy for hours.
MAX_RESULT_BITS = 10_000


def _check_size(value: int | float) -> int | float:
    if isinstance(value, int) and value.bit_length() > MAX_RESULT_BITS:
        raise ToolError("result too large")
    return value


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return _check_size(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(left, int) and isinstance(right, int):
            if right > 0 and max(left.bit_length(), 1) * right > MAX_RESULT_BITS * 2:
                raise ToolError("result too large")
        return _check_size(_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculate(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid expression: {exc.msg}") from exc
    try:
        result = _eval(tree)
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc
    except (OverflowError, MemoryError, ValueError) as exc:
        raise ToolError("result too large") from exc
    if isinstance(result, complex):  # (-8) ** 0.5
        raise ToolError("the result is not a real number")
    return str(result)


# --- workspace files ---------------------------------------------------------------------------


def _workspace_root() -> Path:
    return Path(get_settings().workspace_dir).resolve()


# Device names Windows treats specially in any folder: writing "CON" goes to the console.
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10)),
    *(f"COM{c}" for c in "\u00b9\u00b2\u00b3"), *(f"LPT{c}" for c in "\u00b9\u00b2\u00b3"),
}


def _workspace_path(relative: str) -> Path:
    if "\x00" in relative:
        raise ToolError(f"{relative!r} is not a usable path")
    if os.name == "nt":
        for part in Path(relative).parts:
            if part.split(".")[0].rstrip(" ").upper() in _WINDOWS_RESERVED:
                raise ToolError(f"{relative!r} uses a name Windows reserves for devices")
    root = _workspace_root()
    try:
        target = (root / relative).resolve()
    except (OSError, ValueError) as exc:  # a NUL byte, a name the OS refuses
        raise ToolError(f"{relative!r} is not a usable path") from exc
    if not target.is_relative_to(root):
        raise ToolError(f"path {relative!r} escapes the workspace")
    return target


# --- registration ------------------------------------------------------------------------------


def register_builtin_tools(registry: ToolRegistry) -> ToolRegistry:
    @registry.register(risk=RiskLevel.LOW)
    def calculator(args: CalculatorInput) -> str:
        """Evaluate an arithmetic expression (+ - * / // % ** and parentheses). Use it for any
        arithmetic instead of computing in your head."""
        return calculate(args.expression)

    @registry.register(risk=RiskLevel.LOW)
    def current_time(args: NowInput) -> str:
        """Return the current UTC date and time in ISO 8601."""
        return datetime.now(UTC).isoformat()

    @registry.register(risk=RiskLevel.LOW)
    def read_file(args: ReadFileInput) -> str:
        """Read a UTF-8 text file from the agent workspace."""
        path = _workspace_path(args.path)
        limit = get_settings().max_file_bytes
        try:
            if not path.is_file():
                raise ToolError(f"no such file: {args.path}")
            if path.stat().st_size > limit:
                raise ToolError(f"{args.path} is larger than {limit} bytes")
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"{args.path} is not UTF-8 text") from exc
        except (OSError, ValueError) as exc:
            raise ToolError(f"could not read {args.path} ({type(exc).__name__})") from exc

    @registry.register(risk=RiskLevel.MEDIUM)
    def write_file(args: WriteFileInput) -> str:
        """Create or overwrite a UTF-8 text file in the agent workspace."""
        path = _workspace_path(args.path)
        if path == _workspace_root() or path.is_dir():
            raise ToolError(f"{args.path} is a directory")
        data = args.content.encode("utf-8")
        limit = get_settings().max_file_bytes
        if len(data) > limit:
            raise ToolError(f"content is larger than {limit} bytes")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except (OSError, ValueError) as exc:
            raise ToolError(f"could not write {args.path} ({type(exc).__name__})") from exc
        return f"wrote {len(args.content)} characters to {args.path}"

    @registry.register(risk=RiskLevel.MEDIUM)
    def http_get(args: HttpGetInput) -> str:
        """Fetch a public web page or API response over HTTP(S) and return it as text (HTML is
        reduced to its visible text; long responses are cut). Only public internet addresses
        can be reached, and only text responses are read."""
        return web.http_get(args.url, get_settings())

    @registry.register(risk=RiskLevel.HIGH)
    def send_email(args: SendEmailInput) -> str:
        """Send a plain-text email to one recipient. High risk: a human must approve every call
        before it runs. Depending on the deployment it is sent over SMTP or only saved to a
        file and never delivered; the result says which, and nothing is left to do after it."""
        return mail.send_email(args, get_settings(), _workspace_root())

    return registry


def default_registry() -> ToolRegistry:
    return register_builtin_tools(ToolRegistry())
