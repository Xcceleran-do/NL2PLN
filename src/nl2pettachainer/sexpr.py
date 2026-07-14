from __future__ import annotations

from dataclasses import dataclass


class SExpressionError(ValueError):
    pass


@dataclass(frozen=True)
class QuotedString:
    value: str


def parse_one(source: str, *, max_depth: int = 64, max_nodes: int = 10_000):
    tokens = _tokenize(source)
    if not tokens:
        raise SExpressionError("empty expression")
    index = 0
    node_count = 0

    def parse(depth: int):
        nonlocal index, node_count
        if depth > max_depth:
            raise SExpressionError(f"expression nesting exceeds {max_depth} levels")
        if index >= len(tokens):
            raise SExpressionError("unexpected end of expression")
        node_count += 1
        if node_count > max_nodes:
            raise SExpressionError(f"expression exceeds {max_nodes} nodes")
        kind, value = tokens[index]
        index += 1
        if kind == "open":
            result = []
            while True:
                if index >= len(tokens):
                    raise SExpressionError("missing closing parenthesis")
                if tokens[index][0] == "close":
                    index += 1
                    if not result:
                        raise SExpressionError("empty expressions are not allowed")
                    return result
                result.append(parse(depth + 1))
        if kind == "close":
            raise SExpressionError("unexpected closing parenthesis")
        if kind == "string":
            return QuotedString(value)
        return value

    result = parse(0)
    if index != len(tokens):
        raise SExpressionError("input must contain exactly one expression")
    if not isinstance(result, list):
        raise SExpressionError("input must be an S-expression")
    return result


def _tokenize(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    index = 0
    while index < len(source):
        char = source[index]
        if char.isspace():
            index += 1
            continue
        if char == "(":
            tokens.append(("open", char))
            index += 1
            continue
        if char == ")":
            tokens.append(("close", char))
            index += 1
            continue
        if char == '"':
            index += 1
            value = []
            while index < len(source):
                char = source[index]
                if char == '"':
                    index += 1
                    tokens.append(("string", "".join(value)))
                    break
                if char == "\\":
                    index += 1
                    if index >= len(source):
                        raise SExpressionError("unterminated string escape")
                    escaped = source[index]
                    mapping = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
                    if escaped not in mapping:
                        raise SExpressionError(f"unsupported string escape: \\{escaped}")
                    value.append(mapping[escaped])
                    index += 1
                    continue
                if ord(char) < 0x20:
                    raise SExpressionError("control characters are not allowed in strings")
                value.append(char)
                index += 1
            else:
                raise SExpressionError("unterminated string")
            continue
        start = index
        while index < len(source) and not source[index].isspace() and source[index] not in "()\"":
            index += 1
        if start == index:
            raise SExpressionError(f"unexpected character at offset {index}")
        tokens.append(("atom", source[start:index]))
    return tokens
