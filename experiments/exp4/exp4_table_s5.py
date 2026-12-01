#!/usr/bin/env python3
"""Table S5 (live editing) from per-edit result.json files.

Usage: exp4_table_s5.py STUDENT_DIR [TEACHER_DIR ...]
Each DIR holds <clip_id>/result.json as written by exp4_edit.py (student) or exp4_offline.py (teachers).
Only add and remove edits enter the table (ground swaps are reported separately). An edit counts only if the student
run has a class score (edit region of at least 50 px visible in the last 2 s); teacher rows use the same edits, so all
rows compare the same set.
"""
import glob, json, math, os, sys


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*", "result.json")):
        r = json.load(open(f))
        if r.get("kind") in ("add", "remove"):
            out[r["clip_id"]] = r
    return out


def scored(r):
    v = r.get("edit_acc")
    return v is not None and math.isfinite(v)


def mean(rs, k):
    return 100.0 * sum(r[k] for r in rs) / len(rs)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    stu = load(sys.argv[1])
    keep = sorted(c for c, r in stu.items() if scored(r))
    print(f"student: {len(stu)} add/remove edits run, {len(keep)} scored")
    for kind in ("add", "remove"):
        run = [r for r in stu.values() if r["kind"] == kind]
        rs = [stu[c] for c in keep if stu[c]["kind"] == kind]
        print(f"  {kind:6s} n={len(rs)} of {len(run)}  without {mean(rs, 'baseline_acc'):.1f}%  with {mean(rs, 'edit_acc'):.1f}%")
    rs = [stu[c] for c in keep]
    print(f"  all    n={len(rs)}  without {mean(rs, 'baseline_acc'):.1f}%  with {mean(rs, 'edit_acc'):.1f}%")
    for d in sys.argv[2:]:
        t = load(d)
        rs = [t[c] for c in keep if c in t and scored(t[c])]
        print(f"{os.path.basename(os.path.normpath(d))}: n={len(rs)}  without {mean(rs, 'baseline_acc'):.1f}%  with {mean(rs, 'edit_acc'):.1f}%")


if __name__ == "__main__":
    main()
