"""Guard against fitting outside a fold: `.fit(` may appear only in model/representation code,
which the experiment drivers call with training-fold data."""
import re

from src.data.splits import ROOT

ALLOWED = {"src/models", "src/repr"}


def test_fit_calls_only_in_models_and_representations():
    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if any(rel.startswith(a) for a in ALLOWED):
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            code = line.split("#")[0]
            if re.search(r"\.fit(_transform)?\(", code) and "model.fit(" not in code and "rep.fit_transform(" not in code:
                offenders.append(f"{rel}:{i}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
