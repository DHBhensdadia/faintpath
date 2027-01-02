"""Count how often the evidence for a candidate leads to the right answer."""

import csv
import io
from collections.abc import Callable, Sequence
from dataclasses import replace

from faintpath.bench.evidence_cases import CHANCE, KNOWN, PLANTED, Case
from faintpath.evidence import Answer, Evidence, Look

WRONG = {KNOWN: Answer.NOTHING, PLANTED: Answer.NOTHING, CHANCE: Answer.THERE}
"""The answer that is a mistake."""
RIGHT = {KNOWN: Answer.THERE, PLANTED: Answer.THERE, CHANCE: Answer.NOTHING}
WORDS = {
    KNOWN: "Known bodies, without their names",
    PLANTED: "Planted bodies at 80 to 500 AU, without ZTF",
    CHANCE: "Signals that chance explains",
}
SOURCES: dict[str, Callable[[Look], bool]] = {
    "everything": lambda _: True,
    "only ZTF": lambda look: look.name.startswith("ZTF"),
    "only other visits": lambda look: look.name.startswith("SPHEREx"),
}


COLUMNS = """truth name search number signal chance distance_au answer
images found_sigma body_sigma chance_sigma times covered"""


def with_only(evidence: Evidence, own: Callable[[Look], bool]) -> Evidence:
    """Return the evidence with only a part of the images that were looked at."""
    return replace(evidence, looks=tuple(look for look in evidence.looks if own(look)))


def page(cases: Sequence[Case]) -> str:
    """Return the tables with all answers, and the list of all mistakes."""
    lines = [
        "| Truth | Images | Cases | There again | Undecided | Not there | Wrong |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for kind, words in WORDS.items():
        for source, own in SOURCES.items():
            found = [with_only(case.evidence, own) for case in cases if case.kind == kind]
            found = [evidence for evidence in found if evidence.looks]
            if not found:
                continue
            answers = [evidence.answer for evidence in found]
            counts = [answers.count(a) for a in (Answer.THERE, Answer.UNDECIDED, Answer.NOTHING)]
            wrong = answers.count(WRONG[kind]) / len(found)
            numbers = " | ".join(str(number) for number in (len(found), *counts))
            lines.append(f"| {words} | {source} | {numbers} | {100 * wrong:.1f} % |")
    unseen = sum(not case.evidence.looks for case in cases)
    lines += [
        "",
        f"{unseen} of {len(cases)} cases have no other image at all. They stay undecided.",
    ]
    mistakes = [case for case in cases if case.evidence.answer is WRONG[case.kind]]
    lines += ["", f"Mistakes: {len(mistakes) or 'none'}"]
    return "\n".join([*lines, *(f"- {_mistake(case)}" for case in mistakes), ""])


def _mistake(case: Case) -> str:
    """Say what was wrong in one case."""
    looks = ", ".join(
        f"{row.name} {row.found:.1f} of {row.expected:.1f} σ"
        for look in case.evidence.looks
        for row in look.rows
    )
    who = case.name or case.kind
    signal = case.evidence.candidate.signal
    return f"{who} ({case.search}, {signal:.1f} σ): {looks}"


def table(cases: Sequence[Case]) -> str:
    """Return all cases as a CSV table, a line for each set of images."""
    file = io.StringIO()
    lines = csv.writer(file, lineterminator="\n")
    lines.writerow(COLUMNS.split())
    for case in cases:
        evidence = case.evidence
        candidate = evidence.candidate
        head = [
            case.kind,
            case.name,
            case.search,
            evidence.number,
            f"{candidate.signal:.2f}",
            f"{evidence.false:.3g}",
            f"{candidate.distance:.1f}",
            evidence.answer,
        ]
        for look in evidence.looks:
            for row in look.rows:
                values = [f"{value:.2f}" for value in (row.found, row.expected, row.usual)]
                lines.writerow(
                    [*head, row.name, *values, f"{look.times:.3g}", f"{look.covered:.2f}"]
                )
        if not evidence.looks:
            lines.writerow([*head, "", "", "", "", "", ""])
    return file.getvalue()
