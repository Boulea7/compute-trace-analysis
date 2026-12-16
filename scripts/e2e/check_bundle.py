"""A CTA bundle must analyze to the same numbers as the raw trace it came from.

usage: python check_bundle.py <name> <bundle> <raw> [--ignore TABLE ...]

``--ignore kernels`` drops the ``kernels`` comparison and its detail tables.
Prints one PASS or FAIL line.
"""

import math
import os
import sys

import polars as pl

import cta


def tables(path):
    """Returns every summary and detail table of a report, by name."""
    report = cta.analyze(path, cache_dir=os.environ.get("E2E_CACHE", ".cta_cache"))
    # Column and table names carry the group label: replace it with "L".
    label = next(iter(report.groups)).label
    out = {}
    for name, result in report.aspects.items():
        out[name] = report.to_polars(name)
        for detail in result.details:
            key = f"{name}.{detail.replace(label, 'L')}"
            out[key] = report.to_polars(name, table=detail)
    return {
        key: table.rename({c: c.replace(label, "L") for c in table.columns})
        for key, table in out.items()
    }


def difference(a, b):
    """Returns how two tables differ, or None."""
    if a.columns != b.columns or a.height != b.height:
        return f"shape {a.shape} vs {b.shape}"
    keys = [c for c, t in a.schema.items() if t == pl.String]
    if keys:
        a, b = a.sort(keys, maintain_order=True), b.sort(keys, maintain_order=True)
    for column in a.columns:
        for x, y in zip(a[column].to_list(), b[column].to_list(), strict=True):
            if isinstance(x, float) and isinstance(y, float):
                same = math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)
                same = same or (math.isnan(x) and math.isnan(y))
            else:
                same = x == y
            if not same:
                return f"{column}: {x!r} vs {y!r}"
    return None


def main():
    name, bundle_path, raw_path = sys.argv[1:4]
    ignored = sys.argv[5:] if sys.argv[4:5] == ["--ignore"] else []
    try:
        bundle, raw = tables(bundle_path), tables(raw_path)
    except Exception as exc:
        print(f"FAIL equiv {name}: {type(exc).__name__}: {str(exc)[:300]}")
        return 1
    for side in (bundle, raw):
        for key in [k for k in side if k.split(".")[0] in ignored]:
            del side[key]
    problems = []
    if set(bundle) != set(raw):
        problems.append(
            f"only-bundle={sorted(set(bundle) - set(raw))} "
            f"only-raw={sorted(set(raw) - set(bundle))}"
        )
    for key in sorted(set(bundle) & set(raw)):
        why = difference(bundle[key], raw[key])
        if why:
            problems.append(f"{key} [{why}]")
    if problems:
        print(f"FAIL equiv {name}: {'; '.join(problems)[:600]}")
        return 1
    aspects = ",".join(sorted(k for k in bundle if "." not in k))
    note = f" (ignored: {','.join(ignored)})" if ignored else ""
    print(f"PASS equiv {name}: {len(bundle)} tables, aspects={aspects}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
