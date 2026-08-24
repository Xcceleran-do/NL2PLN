import argparse
import os

from pettachainer.pettachainer import PeTTaChainer
from nl2pln import NL2PLNModule

import dspy


DEFAULT_DATA = ["Fido is a dog.",
                "Dogs are Animals."]

DEFAULT_QUERY = "What is Fido?"
DEFAULT_MODEL = os.getenv("DSPY_MODEL", "gemini/gemini-2.5-flash")
DEFAULT_CHAIN_STEPS = int(os.getenv("PETTA_CHAIN_STEPS", "50"))


def configure_dspy(model):
    dspy.configure(lm=dspy.LM(model, temperature=1.0, max_tokens=20000))
    dspy.settings.configure(track_usage=True)


def load_translator():
    training_module = NL2PLNModule()
    training_module.load("src/nl2plnModuleJan2026.json")
    return training_module.nl2pln


def split_top_level(expr):
    expr = expr.strip()
    if not (expr.startswith("(") and expr.endswith(")")):
        return None

    items = []
    item = []
    depth = 0
    for char in expr[1:-1].strip():
        if char.isspace() and depth == 0:
            if item:
                items.append("".join(item))
                item = []
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return None
        item.append(char)

    if depth != 0:
        return None
    if item:
        items.append("".join(item))
    return items


def parse_metta_expr(expr):
    parts = split_top_level(expr)
    if parts is None:
        return expr
    return [parse_metta_expr(part) for part in parts]


def is_query_var(term):
    return isinstance(term, str) and term.startswith("$")


def unify(pattern, value, bindings):
    if is_query_var(pattern):
        bound = bindings.get(pattern)
        if bound is None:
            bindings[pattern] = value
            return True
        return bound == value

    if isinstance(pattern, list) or isinstance(value, list):
        if not (isinstance(pattern, list) and isinstance(value, list)):
            return False
        if len(pattern) != len(value):
            return False
        for p_item, v_item in zip(pattern, value):
            if not unify(p_item, v_item, bindings):
                return False
        return True

    return pattern == value


def match_and_subset(pattern_items, value_items, bindings):
    if not pattern_items:
        return True

    first, rest = pattern_items[0], pattern_items[1:]
    for index, candidate in enumerate(value_items):
        next_bindings = dict(bindings)
        if unify(first, candidate, next_bindings):
            remaining = value_items[:index] + value_items[index + 1:]
            if match_and_subset(rest, remaining, next_bindings):
                bindings.update(next_bindings)
                return True
    return False


def type_matches_query(query_type, fact_type):
    query_expr = parse_metta_expr(query_type)
    fact_expr = parse_metta_expr(fact_type)
    bindings = {}

    if (
        isinstance(query_expr, list)
        and isinstance(fact_expr, list)
        and query_expr
        and fact_expr
        and query_expr[0] == "And"
        and fact_expr[0] == "And"
    ):
        return match_and_subset(query_expr[1:], fact_expr[1:], bindings)

    return unify(query_expr, fact_expr, bindings)


def parse_statement(stmt):
    parts = split_top_level(stmt)
    if not parts or len(parts) != 4 or parts[0] != ":":
        return None
    return parts[1], parts[2], parts[3]


def flatten_top_level_and(items):
    flat_items = []
    for item in items:
        parts = split_top_level(item)
        if parts and parts[0] == "And":
            flat_items.extend(parts[1:])
        else:
            flat_items.append(item)
    return flat_items


def normalize_implication_side(expr, wrapper):
    """Normalize one side of an Implication to PeTTaChainer's direct form.

    PeTTaChainer takes the antecedent and consequent directly: a single conjunct
    is a bare expression and a conjunction is an explicit ``And``. The retired
    ``(Premises ...)``/``(Conclusions ...)`` wrappers are still unwrapped here so
    that an LLM which emits the old shape is repaired rather than rejected.
    """
    parts = split_top_level(expr)
    if parts and parts[0] == wrapper:
        items = parts[1:]
    else:
        items = [expr]

    items = flatten_top_level_and(items)

    if not items:
        raise ValueError(f"an Implication {wrapper} side cannot be empty")
    if len(items) == 1:
        return items[0]
    return f"(And {' '.join(items)})"


def normalize_pln_statement(stmt):
    parsed = parse_statement(stmt)
    if parsed is None:
        return stmt

    proof, statement, tv = parsed
    implication = split_top_level(statement)
    if not implication or len(implication) != 3 or implication[0] != "Implication":
        return stmt

    premise = normalize_implication_side(implication[1], "Premises")
    conclusion = normalize_implication_side(implication[2], "Conclusions")
    return f"(: {proof} (Implication {premise} {conclusion}) {tv})"


def add_fact(module, metta_handler, fact, context):
    stmts = [normalize_pln_statement(stmt) for stmt in module(sentences=[fact], context=context).pln_light]
    for stmt in stmts:
        print(f"Adding statement: {stmt}")
        metta_handler.add_atom(stmt)
    return stmts


def materialize_inferences(metta_handler, steps):
    print(f"Forward chaining: {metta_handler.forward_chain(steps=steps)}")


def query_materialized(metta_handler, pln_query):
    exact = metta_handler.handler.process_metta_string(
        f"!(let (: $_qprf $qtype $_qtv) (eval {pln_query}) "
        f"(match &kb ($qtype ({metta_handler.kb} MAIN Nil) $prf $tv) "
        f"(: $prf $qtype $tv)))"
    )
    if exact:
        return exact

    query_types = metta_handler.handler.process_metta_string(
        f"!(let (: $_qprf $qtype $_qtv) (eval {pln_query}) $qtype)"
    )
    facts = metta_handler.handler.process_metta_string(
        f"!(match &kb ($type ({metta_handler.kb} MAIN Nil) $prf $tv) "
        f"(: $prf $type $tv))"
    )

    matches = []
    for query_type in query_types:
        for fact in facts:
            parsed = parse_statement(fact)
            if parsed is None:
                continue
            _, fact_type, _ = parsed
            if type_matches_query(query_type, fact_type):
                matches.append(fact)
    return matches


def run_query(module, metta_handler, question, context):
    pln_queries = module(sentences=[question], context=context).pln_light
    for pln_query in pln_queries:
        result = query_materialized(metta_handler, pln_query)
        print(f"Query: {pln_query} Result:")
        print(result)


def run_example(module, chain_steps):
    metta_handler = PeTTaChainer()
    context = []

    for elem in DEFAULT_DATA:
        context.extend(add_fact(module, metta_handler, elem, context))

    materialize_inferences(metta_handler, chain_steps)
    run_query(module, metta_handler, DEFAULT_QUERY, context)


def read_facts():
    print("Enter facts, one per line. Submit a blank line when done.")
    facts = []
    while True:
        try:
            line = input("fact> ").strip()
        except EOFError:
            return None
        if not line:
            return facts
        facts.append(line)


def run_interactive(module, chain_steps):
    print("Interactive NL2PLN. Use Ctrl-D or :quit to exit.")
    while True:
        facts = read_facts()
        if facts is None:
            print()
            return
        if not facts:
            continue

        metta_handler = PeTTaChainer()
        context = []
        for fact in facts:
            context.extend(add_fact(module, metta_handler, fact, context))

        materialize_inferences(metta_handler, chain_steps)
        print("Ask questions. Blank line starts a new fact set.")
        while True:
            try:
                question = input("query> ").strip()
            except EOFError:
                print()
                return
            if question in {":q", ":quit", "quit", "exit"}:
                return
            if not question:
                break
            run_query(module, metta_handler, question, context)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--chain-steps", type=int, default=DEFAULT_CHAIN_STEPS)
    args = parser.parse_args()

    configure_dspy(args.model)
    module = load_translator()

    if args.interactive:
        run_interactive(module, args.chain_steps)
    else:
        run_example(module, args.chain_steps)


if __name__ == "__main__":
    main()

#Notes:
#For larger systems we should provide a context here of sentnences and their pln representation using the same or similar concepts
#Retrived from the knowledge base using Embeddings or similar. This ensures that the representations stay consistent making the reasoning simpler.
