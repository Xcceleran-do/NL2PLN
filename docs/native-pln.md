# Native PLN integration tests

[`test_native_pln_integration.py`](../tests/test_native_pln_integration.py) runs
PeTTaChainer directly in Python. One test passes an NL2PLN draft through the
production compiler and submits the resulting statements and query. The other
cases use native MeTTa to isolate engine behavior. No model, credentials, HTTP
service, database or Horn solver is needed.

## Verified environment

Both projects declare Python `>=3.10` and have `.python-version` set to 3.10.
The pinned PeTTa package lists SWI-Prolog `>=9.3.x`. The following combination
was tested on x86-64 Linux. Other versions within those ranges remain untested.

| Component | Tested version or revision |
| --- | --- |
| CPython / uv / SWI-Prolog | 3.12.15 / 0.13.12 / 11.0.0 |
| NL2PLN production code | nl2pettachainer 0.2.0 at `556c65e813e7fe19270a5f066bb88142b3340eca` plus these tests |
| PeTTaChainer | 0.3.0 at `d8c2d7789969d5b1d220a0b98459a511c96ed6c6` |
| PeTTa | 0.1.0 at `e038e4dbb587e48fdb9d14990966108d38fde0b3` |
| Janus-SWI / sexpdata | 1.5.2 / 1.0.2 |
| DSPy / LiteLLM / Pydantic / HTTPX | 3.0.4 / 1.80.7 / 2.12.5 / 0.28.1 |

## Shared environment

Start in the parent directory containing `NL2PLN/` and `PeTTaChainer/`. Have
Git, uv, a C build toolchain and SWI-Prolog with development headers available
before building Janus. PeTTaChainer's `pyproject.toml` pins Janus and fetches
PeTTa from Git. A third checkout is unnecessary.

**For a new environment only**, run the following in Bash. If the shared
`.venv` already exists, go straight to verification. NL2PLN's development
lock entries reference PeTTaChainer 0.1.0 and a local `../PeTTa`. Use the
production exports from the two revisions above. Keep NL2PLN's pins for
shared packages, append the remaining PeTTaChainer pins and check both
manifests during resolution. This merge assumes the package names and
markers in these specific lockfiles. Recheck it when either revision changes.

```bash
uv venv --python 3.12.15 .venv
for repo in NL2PLN PeTTaChainer; do
  uv export --project "$repo" --frozen --no-dev --no-emit-project \
    --no-hashes --no-header --no-annotate > ".venv/$repo.txt"
done
awk -F '==| @ ' 'NR == FNR {seen[$1]=1; print; next} !($1 in seen)' \
  .venv/NL2PLN.txt .venv/PeTTaChainer.txt > .venv/requirements.txt
uv pip install --python .venv/bin/python --no-sources \
  -r NL2PLN/pyproject.toml -r PeTTaChainer/pyproject.toml -r .venv/requirements.txt
uv pip install --python .venv/bin/python --no-deps --no-sources -e ./NL2PLN -e ./PeTTaChainer
```

## Verify the native runtime

Run from the same parent directory. The last line on the verified system
prints `110000 PeTTa ['PLN']`. The number is SWI-Prolog's version flag.

```bash
uv pip check --python .venv/bin/python
swipl --version
.venv/bin/python -B - <<'PY'
import janus_swi as janus
from petta import PeTTa
from pettachainer import PeTTaChainer

version = janus.query_once("current_prolog_flag(version, V)")
assert version["truth"]
engine = PeTTaChainer(logic_config="pln")
assert isinstance(engine.handler, PeTTa)
logic = engine.handler.process_metta_string("!(current-logic)")
assert logic == ["PLN"]
print(version["V"], type(engine.handler).__name__, logic)
PY
```

## Run the tests

NL2PLN's `dev` extra requires pytest 9 and PeTTaChainer's `test` extra requires
pytest 8.4 through 8.x. Keep both extras out of the shared environment.
This temporary overlay uses NL2PLN's locked test versions. The shared
environment already supplies packaging 25.0 and Pygments 2.19.2.

```bash
(
  set -e
  cd NL2PLN
  overlay=$(mktemp -d)
  trap 'rm -rf "$overlay"' EXIT
  uv pip install --python ../.venv/bin/python --target "$overlay/pytest" --no-deps \
    pytest==9.0.1 iniconfig==2.3.0 pluggy==1.6.0
  export PYTHONPATH="$overlay/pytest" LITELLM_LOCAL_MODEL_COST_MAP=True DSPY_CACHEDIR="$overlay/dspy"
  timeout 120s ../.venv/bin/python -B -m pytest -p no:cacheprovider -q -rs tests/test_native_pln_integration.py
  timeout 120s ../.venv/bin/python -B -m pytest -p no:cacheprovider -q -rs
)
```

The first run should pass ten native tests. The second runs the full suite.
Check the skip reasons printed by `-rs`. Missing native imports skip the module,
so a green full suite alone cannot confirm native execution. Initialization
errors and a wrong handler or logic fail the tests. Queries use
`timeout_sec=0` to stay in the live process because timed workers can replay
inputs in another process. GNU `timeout` bounds each test run externally.

## Interpreting the cases

- **Missing evidence and search.** In an open-world ProofWriter task, absence
  of a proof alone cannot establish falsity. Here both polarities of an
  unrelated goal return `[]`. The same empty list occurs for a provable
  three-rule chain at one step. At 200 steps the chain succeeds. An empty
  list carries no stopping reason. A process timeout is a separate failure.
- **Negation.** Native `(Not (Musician Socrates))` with `(STV 1 1)` yields
  strength 0 and confidence 1 for the positive atom. The negative query
  recovers strength 1 from the same evidence. The default HTTP
  [contract](../src/nl2pettachainer/contract.py) rejects nested atom arguments
  and the [compiler](../src/nl2pettachainer/compiler.py) emits STVs. The
  explicit `Not` and two-branch conditional truth value (`CTV`) tests therefore
  use native inputs. The [augmented pipeline](augmented.md) separately opts
  into typed, single-atom negation through the production compiler.
- **Probabilistic reasoning.** The CTV test independently propagates the
  variances in PeTTaChainer's `pettachainer/metta/tv_formulas.metta` using
  the evidence constant 800. In the inversion case, mortality and
  Human → Mortal leave humanity undecided by classical deduction. Adding
  observations with both base rates at 1/2 enables a native inverted proof
  with strength 1 and confidence about `1e-6`. Strength alone cannot establish
  classical entailment. These tests assign no benchmark labels.
- **Isolation.** Two live instances are exercised sequentially in one process.
  Facts, an implication and a materialized conclusion remain local to their
  respective knowledge bases. This covers neither concurrent access nor
  worker restarts, persistent state or reclamation of shared runtime memory.
