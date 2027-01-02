"""Permanent UI & Python 3.11 Regression Suite (Streamlit AppTest + AST Gate).

Run locally or in CI (`python scripts/verify_ui_apptest.py`) before deploying:
1. Verifies Python 3.11 AST compatibility (no nested f-string quotes, no PEP-695/3.12 generics/type statements).
2. Compiles core Python entrypoints via `py_compile`.
3. Boots the real `streamlit_app.py` via `streamlit.testing.v1.AppTest` and traverses
   every primary tab, asset class, sub-tab, theme, and client query view cleanly.
"""

import ast
from pathlib import Path
import py_compile
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_py311_compat() -> list[str]:
    """Catch Python 3.12+ constructs (PEP 701 nested quotes, PEP 695 type/generics) before Python 3.11 cloud boot."""
    errors: list[str] = []
    targets = [ROOT / "streamlit_app.py"] + sorted((ROOT / "backtests").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    pep695_def = re.compile(r"^\s*(?:async\s+)?def\s+\w+\[[^\]]+\]\s*\(", re.MULTILINE)
    pep695_cls = re.compile(r"^\s*class\s+\w+\[[^\]]+\]", re.MULTILINE)
    pep695_type = re.compile(r"^\s*type\s+\w+(?:\[[^\]]+\])?\s*=", re.MULTILINE)

    for p in targets:
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(p))
        except SyntaxError as exc:
            errors.append(f"{p.name}: SyntaxError {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                seg = ast.get_source_segment(src, node) or ""
                body = seg.lstrip("fFrRuUbB")
                if not body:
                    continue
                quote = '"""' if body.startswith('"""') else ("'''" if body.startswith("'''") else body[0])
                if quote in ('"', "'"):
                    for val in node.values:
                        if isinstance(val, ast.FormattedValue):
                            inner = ast.get_source_segment(src, val.value) or ""
                            if quote in inner:
                                errors.append(f"{p.name}:{val.lineno} PEP-701 nested {quote} inside f-string `{inner[:60]}`")

        for pat, label in ((pep695_def, "PEP695 generic def"), (pep695_cls, "PEP695 generic class"), (pep695_type, "PEP695 type alias")):
            for m in pat.finditer(src):
                ln = src[:m.start()].count("\n") + 1
                errors.append(f"{p.name}:{ln} {label} unsupported in Python 3.11: {m.group(0).strip()}")

    return errors


def _assert_clean(at, step_label: str) -> None:
    if at.exception:
        msgs = "; ".join(str(ex.value) for ex in at.exception)
        raise AssertionError(f"[{step_label}] Streamlit Exception: {msgs}")
    if at.error:
        msgs = "; ".join(str(er.value) for er in at.error)
        raise AssertionError(f"[{step_label}] Streamlit Error banner: {msgs}")


def _pick_group(at, key: str, value: str, label: str) -> None:
    grp = at.button_group(key=key)
    try:
        grp.set_value(value).run()
    except Exception:
        grp.set_value([value]).run()
    _assert_clean(at, label)


def _find_opt(at, key: str, prefix: str) -> str:
    opts = at.button_group(key=key).options
    for opt in opts:
        if str(opt).startswith(prefix):
            return str(opt)
    raise AssertionError(f"Option starting with {prefix!r} not found in {key}: {opts}")


def run_apptest_walkthrough() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90)
    at.run()
    _assert_clean(at, "Home initial")

    # Toggle light theme cleanly
    _pick_group(at, "aq_theme_pill", "Frost Light", "Theme Frost Light")

    # Portfolio -> All
    _pick_group(at, "aq_primary_pill", "Portfolio", "Portfolio -> All")

    # Portfolio -> Stocks (Cash) & heavy analytical tabs
    _pick_group(at, "aq_asset_pill", "Stocks (Cash)", "Portfolio -> Stocks")
    for sub in ("Mid-Month Guard", "Risk, Beta & Events", "Client Basket & Stress Test", "Sectors", "Closed Trades", "Tax Harvester & Rules"):
        target = _find_opt(at, "aq_stk_pill", sub)
        _pick_group(at, "aq_stk_pill", target, f"Stocks -> {sub}")
        if sub == "Client Basket & Stress Test":
            at.selectbox(key="sel_cli_src").set_value("Fresh Live FPI 150 Top-8 (Today)").run()
            _assert_clean(at, "Client Basket Fresh Live Mode")
            at.selectbox(key="sel_cli_src").set_value("Custom Client Stocks (Other Broker / Own List)").run()
            _assert_clean(at, "Client Basket Custom Stocks Mode")
            _pick_group(at, "aq_cli_sub", _find_opt(at, "aq_cli_sub", "2."), "Client -> Manual Manager")
            _pick_group(at, "aq_cli_sub", _find_opt(at, "aq_cli_sub", "3."), "Client -> All Clients & 5Y Proof")

    # Portfolio -> Options (0% Naked) -> Bull Put + Tail-Hedge + Open/Closed + Rules
    _pick_group(at, "aq_asset_pill", "Options (0% Naked)", "Portfolio -> Options")
    at.selectbox(key="aq_opt_hmode").set_value("Bull Put Spread (Bullish Hedge)").run()
    _assert_clean(at, "Options Bull Put")
    at.selectbox(key="aq_opt_hmode").set_value("Tail-Hedge Defense (Put Debit Spread)").run()
    _assert_clean(at, "Options Tail-Hedge")
    for sub_pre in ("2. Open & Closed", "3. Rules & Charges"):
        target = _find_opt(at, "aq_opt_sub_pill", sub_pre)
        _pick_group(at, "aq_opt_sub_pill", target, f"Options -> {sub_pre}")

    # Remaining primary tabs incl. Options sub-views in Positions/Orders & Quant CIO
    for p_pre in ("Positions", "Orders", "Money", "📊 Quant CIO"):
        p_val = _find_opt(at, "aq_primary_pill", p_pre)
        _pick_group(at, "aq_primary_pill", p_val, f"Tab {p_pre}")
        if p_pre == "Positions":
            _pick_group(at, "aq_pos_pill", "Options (Hedged)", "Positions -> Options")
        elif p_pre == "Orders":
            _pick_group(at, "aq_ord_pill", _find_opt(at, "aq_ord_pill", "Options Orders"), "Orders -> Options")
        elif p_pre.startswith("📊"):
            at.chat_input(key="jarvis_chat_in").set_value("Give portfolio summary, STCG tax lots and NIFTY hedge odds").run()
            _assert_clean(at, "Quant CIO Chat Query")

    # Read-Only Client & SEBI-Neutral modes (must NOT expose Quant CIO)
    for label, qp in (("Client View", {"view": "client"}), ("SEBI-Neutral View", {"view": "client", "neutral": "1"})):
        ac = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90)
        for k, v in qp.items():
            ac.query_params[k] = v
        ac.run()
        _assert_clean(ac, label)
        cli_nav_opts = [str(o) for o in ac.button_group(key="aq_primary_pill").options]
        assert all("Quant CIO" not in o and "J.A.R.V.I.S." not in o for o in cli_nav_opts), f"Advisor Copilot leaked into {label}: {cli_nav_opts}"


def check_workflows_yaml() -> list[str]:
    """Validate all GitHub Actions workflow YAML files cleanly."""
    import yaml

    wf_errors: list[str] = []
    wf_dir = ROOT / ".github" / "workflows"
    if not wf_dir.exists():
        return wf_errors
    for yml_p in sorted(wf_dir.glob("*.yml")):
        try:
            yaml.safe_load(yml_p.read_text(encoding="utf-8"))
        except Exception as exc:
            wf_errors.append(f"{yml_p.name}: YAML Error {exc}")
    return wf_errors


def main() -> int:
    errs = check_py311_compat()
    if errs:
        print("PY311_COMPAT_FAIL:", errs)
        return 1
    print("PY311_COMPAT_PASS")

    wf_errs = check_workflows_yaml()
    if wf_errs:
        print("WORKFLOW_YAML_FAIL:", wf_errs)
        return 1
    print("WORKFLOW_YAML_PASS")

    py_files = [ROOT / "streamlit_app.py"] + sorted((ROOT / "backtests").glob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"PY_COMPILE_PASS: {len(py_files)} files")

    run_apptest_walkthrough()
    print("STREAMLIT_APPTEST_ALL_TABS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
