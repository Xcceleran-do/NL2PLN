"""Private JSON subprocess protocol. One engine per example, no HTTP worker."""

import json
import sys
from time import perf_counter

from .formalization import Program
from .native import Search, parse_answer


def emit(stage: str, **fields) -> None:
    print("PLN:" + json.dumps({"stage": stage, **fields}), flush=True)


def execute(program: Program, search: Search) -> None:
    start = perf_counter()
    from petta import PeTTa
    from pettachainer import PeTTaChainer

    engine = PeTTaChainer(logic_config="pln")
    if not isinstance(engine.handler, PeTTa):
        raise RuntimeError("native PeTTa handler required")
    if engine.handler.process_metta_string("!(current-logic)") != ["PLN"]:
        raise RuntimeError("native PLN logic required")
    emit("initialization", seconds=perf_counter() - start)
    start = perf_counter()
    for statement in program.statements:
        if not engine.add_atom(statement):
            raise RuntimeError("native insertion returned no result")
    emit("insertion", seconds=perf_counter() - start)

    for steps in (search.steps, search.confirm_steps):
        found = False
        for side in ("query", "complement"):
            source = getattr(program, side)
            start = perf_counter()
            raw = engine.query(source, steps=steps, timeout_sec=0)
            seconds = perf_counter() - start
            found |= bool(raw)
            answers = []
            try:
                answers = [parse_answer(line, source).model_dump() for line in raw]
            finally:
                emit("query", side=side, steps=steps, seconds=seconds, raw=raw, answers=answers)
        if found:
            break
    emit("complete")


def main() -> None:
    try:
        request = json.load(sys.stdin)
        execute(Program.model_validate(request["program"]), Search.model_validate(request["search"]))
    except Exception as exc:
        emit("error", type=type(exc).__name__, message=str(exc))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
