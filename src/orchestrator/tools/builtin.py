"""Example tools. Replace or extend these with your own; each one is one typed function."""

from __future__ import annotations

import ast
import operator
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from orchestrator.config import get_settings
from orchestrator.tools.registry import RiskLevel, ToolError, ToolRegistry

# --- input schemas -----------------------------------------------------------------------------


class CalculatorInput(BaseModel):
    expression: str = Field(description="Arithmetic expression, e.g. '(3 + 4) * 2 / 7'.")


class NowInput(BaseModel):
    pass


class ReadFileInput(BaseModel):
    path: str = Field(description="Path relative to the agent workspace.")


class WriteFileInput(BaseModel):
    path: str = Field(description="Path relative to the agent workspace.")
    content: str = Field(description="Full text to write. Overwrites the file.")


class SendEmailInput(BaseModel):
    to: str = Field(description="Recipient email address.")
    subject: str
    body: str


# --- helpers -----------------------------------------------------------------------------------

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


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError(f"unsupported expression element: {ast.dump(node)[:60]}")


def _workspace_path(relative: str) -> Path:
    root = Path(get_settings().workspace_dir).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ToolError(f"path {relative!r} escapes the workspace")
    return target


# --- registration ------------------------------------------------------------------------------


def register_builtin_tools(registry: ToolRegistry) -> ToolRegistry:
    @registry.register(risk=RiskLevel.LOW)
    def calculator(args: CalculatorInput) -> str:
        """Evaluate an arithmetic expression (+ - * / // % ** and parentheses). Use it for any
        arithmetic instead of computing in your head."""
        try:
            tree = ast.parse(args.expression, mode="eval")
        except SyntaxError as exc:
            raise ToolError(f"not a valid expression: {exc.msg}") from exc
        try:
            return str(_eval(tree))
        except ZeroDivisionError as exc:
            raise ToolError("division by zero") from exc

    @registry.register(risk=RiskLevel.LOW)
    def current_time(args: NowInput) -> str:
        """Return the current UTC date and time in ISO 8601."""
        return datetime.now(UTC).isoformat()

    @registry.register(risk=RiskLevel.LOW)
    def read_file(args: ReadFileInput) -> str:
        """Read a UTF-8 text file from the agent workspace."""
        path = _workspace_path(args.path)
        if not path.is_file():
            raise ToolError(f"no such file: {args.path}")
        return path.read_text(encoding="utf-8")

    @registry.register(risk=RiskLevel.MEDIUM)
    def write_file(args: WriteFileInput) -> str:
        """Create or overwrite a UTF-8 text file in the agent workspace."""
        path = _workspace_path(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        return f"wrote {len(args.content)} characters to {args.path}"

    @registry.register(risk=RiskLevel.HIGH)
    def send_email(args: SendEmailInput) -> str:
        """Send an email on the user's behalf. High risk: a human must approve every call.
        (Demo implementation: records the email in the workspace outbox instead of sending.)"""
        outbox = _workspace_path("outbox")
        outbox.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        (outbox / f"{stamp}.eml").write_text(
            f"To: {args.to}\nSubject: {args.subject}\n\n{args.body}\n", encoding="utf-8"
        )
        return f"email to {args.to} queued in outbox"

    return registry


def default_registry() -> ToolRegistry:
    return register_builtin_tools(ToolRegistry())
