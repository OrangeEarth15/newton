# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""How SolverUIPC scores on Newton's multi-solver tests: a summary of a run, and the tables of the UIPC guide.

    python -m newton.tests.uipc.suite_tables SUITE            the summary of the run SUITE
    python -m newton.tests.uipc.suite_tables SUITE --write    write the tables of docs/solvers/uipc.rst from it
    python -m newton.tests.uipc.suite_tables SUITE --check    exit with 1 unless they are what SUITE gives
    python -m newton.tests.uipc.suite_tables --check          only that docs/solvers/uipc.rst holds both blocks

The file also runs as a script (``python newton/tests/uipc/suite_tables.py``), which imports nothing of Newton.

SUITE holds one directory per configuration of SolverUIPC's options, each with the JUnit XML file (``--junit-report-xml``)
and the output of one run of Newton's test runner per test file, ``test_cable.xml`` beside ``test_cable.log``, the runs
selecting SolverUIPC's cases (``-k _uipc -k UIPC``). A directory's configuration is what the runner's output names on its
line ``SolverUIPC options: {...}``, printed by a runner that gives every SolverUIPC those options; without that line, the
defaults. The lists of ``expected_failures.py`` beside this file give the configurations' order, the cause of every
expected failure and the skips, and the run is checked against them.

Every case of a run ends as one of: pass; expected failure (the runner's output says so; its XML records it as a pass);
unexpected success; failure; error; skipped. A case with subtests takes the worst of its records. The summary prints,
per configuration, the counts and the cases that did not pass, the lists' entries that no case of the run matches, and
the expected failures that the lists do not name (a run of other lists). ``--write`` and ``--check`` need a run of every
configuration of the lists in which every file left its XML, and expected failures that the lists name. They replace
the text between the comment lines ``.. BEGIN GENERATED: NAME`` and ``.. END GENERATED: NAME`` of
docs/solvers/uipc.rst: ``newton-scores`` holds the counts per configuration and the cases that neither pass nor fail as
expected, ``newton-causes`` the expected failures by cause.
"""

import argparse
import ast
import collections
import importlib.util
import os
import re
import sys
import textwrap
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # the repository: newton/tests/uipc/ is three below
DOC = os.path.join("docs", "solvers", "uipc.rst")
BLOCKS = ("newton-scores", "newton-causes")
OUTCOMES = ("pass", "expected failure", "unexpected success", "failure", "error", "skipped")
# a case's records: the worst decides
_RANK = {"pass": 0, "skipped": 1, "unexpected success": 2, "failure": 3, "error": 4}
_DEVICE = re.compile(r"_(?:cpu|cuda_\d+)$")
_OPTIONS_LINE = re.compile(r"^SolverUIPC options: (\{.*?\})", re.M)
# a result line of Newton's runner: "name (module.Class.name) ... expected failure", at verbosity 2 with the first line
# of the test's docstring on a line of its own before " ... expected failure"
_EXPECTED = re.compile(r"^\S+ \((?P<id>[\w.]+)\)(?: |\n(?!\S+ \([\w.]+\))[^\n]* )\.\.\. expected failure$", re.M)
# a skipped subtest: "name (module.Class.name) (params) ... skipped 'reason'", which the XML records as _SubTest.runTest
_SKIPPED = re.compile(r"^\S+ \((?P<id>[\w.]+)\) \([^\n]*\) \.\.\. skipped\b", re.M)


def configuration_of(directory: str) -> str:
    """The configuration a directory of SUITE ran: ``"default"`` or ``"key=value,..."`` ordered by key."""
    for name in sorted(os.listdir(directory)):
        if name.endswith(".log"):
            with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as f:
                found = _OPTIONS_LINE.search(f.read())
            if found:
                given = ast.literal_eval(found.group(1))
                return ",".join(f"{key}={given[key]}" for key in sorted(given)) or "default"
    return "default"


def _log_cases(pattern: re.Pattern, log: str, stem: str) -> list[str]:
    """The cases of ``stem``'s log that ``pattern`` finds. The runner's ids name the module as it imported it: the
    class and the name, which may hold dots, follow it."""
    return [f"{stem}.{m.group('id').split(f'{stem}.', 1)[-1]}" for m in pattern.finditer(log)]


def _records(xml: str, stem: str) -> list[tuple[str, str, str]]:
    """``(case, outcome, reason)`` of every record of a JUnit XML file of Newton's runner, an expected failure as a
    pass, the reason a skip's message (else empty)."""
    out = []
    for record in ET.parse(xml).getroot().iter("testcase"):
        if record.find("error") is not None:
            outcome = "error"
        elif record.find("failure") is not None:
            unexpected = record.find("failure").get("message") == "unexpected success"
            outcome = "unexpected success" if unexpected else "failure"
        elif record.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "pass"
        reason = record.find("skipped").get("message", "") if outcome == "skipped" else ""
        out.append((f"{stem}.{record.get('classname')}.{record.get('name')}", outcome, reason))
    return out


def read_run(directory: str):
    """``(outcomes, missing, reasons)`` of one configuration's directory: ``{case: outcome}``, a case being
    ``file.Class.name`` with its device suffix, the test files whose log has no XML beside it, and ``{case: reason}``
    of the skipped cases."""
    outcomes, missing, reasons = {}, [], {}
    for name in sorted(os.listdir(directory)):
        stem, ext = os.path.splitext(name)
        if ext != ".log":
            continue
        xml = os.path.join(directory, stem + ".xml")
        if not os.path.exists(xml):
            missing.append(stem)
            continue
        with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as f:
            log = f.read()
        expected = set(_log_cases(_EXPECTED, log, stem))
        records = _records(xml, stem)
        named = {case for case, _, _ in records}
        # a skipped subtest is recorded as _SubTest.runTest: the log names it
        unnamed = iter(case for case in _log_cases(_SKIPPED, log, stem) if case not in named)
        for recorded, outcome, reason in records:
            case = next(unnamed, recorded) if recorded == f"{stem}._SubTest.runTest" else recorded
            ended = "expected failure" if case in expected and outcome == "pass" else outcome
            if case not in outcomes or _RANK.get(ended, 0) > _RANK.get(outcomes[case], 0):
                outcomes[case] = ended
            if outcome == "skipped":
                reasons[case] = reason
    return outcomes, missing, reasons


def read_suite(suite: str):
    """``{configuration: (outcomes, missing, reasons)}`` of every directory of SUITE that holds a log."""
    runs = {}
    for name in sorted(os.listdir(suite)):
        directory = os.path.join(suite, name)
        if os.path.isdir(directory) and any(f.endswith(".log") for f in os.listdir(directory)):
            config = configuration_of(directory)
            if config in runs:
                sys.exit(f"{suite}: two directories ran the configuration '{config}'")
            runs[config] = read_run(directory)
    if not runs:
        sys.exit(f"{suite}: no directory of logs")
    return runs


def load_lists():
    """``expected_failures.py`` beside this file, loaded on its own (it imports nothing of Newton)."""
    spec = importlib.util.spec_from_file_location(
        "_solveruipc_expected_failures", os.path.join(HERE, "expected_failures.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base(case: str) -> str:
    """A case without its device suffix: the name the lists use."""
    return _DEVICE.sub("", case)


def counts(outcomes: dict) -> collections.Counter:
    return collections.Counter(outcomes.values())


def summary(runs: dict, lists) -> bool:
    """Print the summary; whether the run and the lists agree (no stale entry, no unlisted expected failure, every
    listed skip skipped)."""
    agree = True
    for config, (outcomes, missing, _) in runs.items():
        c = counts(outcomes)
        print(f"== {config}: {len(outcomes)} cases, " + ", ".join(f"{c[o]} {o}" for o in OUTCOMES))
        for stem in missing:
            print(f"   no XML: {stem} (the run of the file did not finish)")
        for outcome in OUTCOMES[1:]:
            for case in sorted(k for k, v in outcomes.items() if v == outcome):
                print(f"   {outcome:18s} {base(case)}")
        listed, skips = lists.expected_failures(config), lists.skipped(config)
        ran = {base(case): outcome for case, outcome in outcomes.items()}
        for case in sorted((set(listed) | set(skips)) - set(ran)):
            if case.split(".")[0] not in missing:
                agree = False
                print(f"   listed, not run    {case}")
        for case in sorted(k for k, v in outcomes.items() if v == "expected failure" and base(k) not in listed):
            agree = False
            print(f"   expected, unlisted {base(case)}")
        for case in sorted(k for k in skips if ran.get(k, "skipped") != "skipped"):
            agree = False
            print(f"   listed skip, ran   {case}")
    return agree


def _rst(text: str) -> str:
    """Text of the lists, whose code is in single backquotes, as reStructuredText's inline literals."""
    return re.sub(r"(?<!`)`([^`]+)`(?!`)", r"``\1``", text)


def label(config: str) -> str:
    """A configuration as the tables show it: default, or its options as keyword arguments."""
    if config == "default":
        return "default"
    return ", ".join(f'``{key}="{value}"``' for key, value in (item.split("=", 1) for item in config.split(",")))


def _table(header: list[str], rows: list[list[str]], widths: list[int] | None = None) -> list[str]:
    """A list-table directive of ``rows`` under ``header``, a cell's text wrapped at 100 characters."""
    out = [".. list-table::", "   :header-rows: 1"]
    if widths:
        out.append("   :widths: " + " ".join(str(w) for w in widths))
    out.append("")
    for row in [header, *rows]:
        for k, cell in enumerate(row):
            first = "   * - " if k == 0 else "     - "
            out.append(textwrap.fill(str(cell), 100, initial_indent=first, subsequent_indent="       ",
                                     break_long_words=False, break_on_hyphens=False))  # fmt: skip
    return out


def _by_file(cases) -> str:
    """Cases (without device suffixes) grouped by their test file: ````file``: ``name``, ``name``; ...``."""
    by_file = collections.defaultdict(list)
    for case in cases:
        file, _, name = case.split(".", 2)
        by_file[file].append(f"``{name}``")
    return "; ".join(f"``{file}``: " + ", ".join(names) for file, names in by_file.items())


def tables(runs: dict, lists) -> tuple[str, str]:
    """The bodies of the blocks newton-scores and newton-causes."""
    configs = [config for config in lists.EXPECTED_FAILURES if config in runs]
    columns = [o for o in OUTCOMES if o != "skipped" or any(counts(runs[k][0])["skipped"] for k in configs)]
    files = {case.split(".")[0] for config in configs for case in runs[config][0]}
    examples = sum(1 for case in runs["default"][0] if case.startswith("test_examples."))
    lead = (
        f"The cases of {len(files)} test files, on CUDA. The {examples} cases of ``test_examples.py`` run Newton's "
        "examples in processes of their own, which the options do not reach: they run by default only."
    )
    lines = [textwrap.fill(lead, 80, break_long_words=False, break_on_hyphens=False), ""]
    rows = [[label(c), len(runs[c][0]), *(counts(runs[c][0])[o] for o in columns)] for c in configs]
    lines += _table(["configuration", "cases", *columns], rows)
    others = [(c, o) for c in configs for o in OUTCOMES[2:] if counts(runs[c][0])[o]]
    if others:
        rows = []
        for config, outcome in others:
            outcomes, _, reasons = runs[config]
            cases = sorted(k for k, v in outcomes.items() if v == outcome)
            # the skipped cases by the reason they give
            for reason in sorted({reasons.get(k, "") for k in cases}) if outcome == "skipped" else [None]:
                # a skip of the lists names its configuration, which the row shows already
                shown = f"{outcome}: {_rst(reason.removeprefix(f'under {config}: '))}" if reason else outcome
                some = [base(k) for k in cases if reason is None or reasons.get(k, "") == reason]
                rows.append([label(config), shown, _by_file(some)])
        lines += ["", "The cases that neither pass nor fail as expected:", ""]
        lines += _table(["configuration", "outcome", "cases"], rows, [20, 25, 55])
    scores = "\n".join(lines) + "\n"
    # the cases that failed as expected, per configuration, without their device suffixes
    expected = {c: {base(k) for k, v in runs[c][0].items() if v == "expected failure"} for c in configs}
    # (cause, the configurations in which the case failed as expected for it) -> cases
    grouped = collections.defaultdict(list)
    for case in sorted(set().union(*expected.values())):
        where = [c for c in configs if case in expected[c]]
        for cause in {lists.expected_failures(c)[case] for c in where}:
            grouped[(cause, tuple(c for c in where if lists.expected_failures(c)[case] == cause))].append(case)
    order = list(lists.CAUSES)
    rows = []
    for (cause, where), cases in sorted(grouped.items(), key=lambda kv: (order.index(kv[0][0]), -len(kv[0][1]))):
        configurations = "all" if len(where) == len(configs) else ", ".join(label(c) for c in where)
        rows.append([_rst(lists.CAUSES[cause]), configurations, _by_file(cases)])
    causes = "\n".join(_table(["cause", "configurations", "cases"], rows, [40, 20, 40])) + "\n"
    return scores, causes


def block(text: str, name: str):
    """The start and end of block ``name``'s body in ``text``: the lines between its two comment lines."""
    pattern = rf"^\.\. BEGIN GENERATED: {name}\b[^\n]*\n\n(.*?)\n^\.\. END GENERATED: {name}$"
    found = list(re.finditer(pattern, text, re.S | re.M))
    if len(found) != 1:
        sys.exit(f"{DOC}: {len(found)} blocks '{name}', expected one")
    return found[0].start(1), found[0].end(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("suite", nargs="?", help="the run: one directory of XML files and logs per configuration")
    ap.add_argument("--write", action="store_true", help=f"write the generated blocks of {DOC}")
    ap.add_argument("--check", action="store_true", help="change nothing; exit with 1 unless the blocks are current")
    args = ap.parse_args()
    path = os.path.join(ROOT, DOC)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if args.suite is None:
        if not args.check or args.write:
            ap.error("give SUITE, or --check alone")
        for name in BLOCKS:
            block(text, name)
        print(f"{DOC}: blocks {', '.join(BLOCKS)} present")
        return
    runs = read_suite(args.suite)
    lists = load_lists()
    agree = summary(runs, lists)
    if not (args.write or args.check):
        return
    absent = [config for config in lists.EXPECTED_FAILURES if config not in runs]
    unfinished = [config for config, (_, missing, _) in runs.items() if missing]
    if absent or unfinished or not agree:
        sys.exit(
            "the run cannot give the tables: "
            + "; ".join(
                [f"no run of {', '.join(absent)}"] * bool(absent)
                + [f"files without XML in {', '.join(unfinished)}"] * bool(unfinished)
                + ["the run's expected failures and skips are not the lists' (above)"] * (not agree)
            )
        )
    ok = True
    for name, body in zip(BLOCKS, tables(runs, lists), strict=True):
        start, end = block(text, name)
        if text[start:end] == body:
            print(f"{DOC}: {name} is up to date")
            continue
        if args.check:
            print(f"{DOC}: {name} is NOT what the run gives")
            ok = False
            continue
        text = text[:start] + body + text[end:]
        print(f"{DOC}: {name} rewritten")
    if args.write:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
