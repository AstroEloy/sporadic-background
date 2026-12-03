"""The cleaned catalogues of the paper, written to SPORADIC_DATA, with the
duplicate reports in SPORADIC_RESULTS.

    CAMS_RAW=CAMS-v2-2013.csv GMN_ALL=GMN_traj_summary_all.txt \
    GMN2025_FILE=traj_summary_yearly_2025.txt python scripts/build_data.py cams gmn2023 gmn2024 gmn2025

    cams      CAMS-v2-2013.csv, the paper's order (58 029 orbits)
    gmnYYYY   from GMN_ALL (the multi-year summary of 2025-04-23), except
              gmn2025, from GMN2025_FILE (the yearly summary of the whole year)

An existing catalogue is not rewritten. The SHA256 of every source file is
recorded in sources.json next to the catalogues.
"""
import hashlib
import json
import os
import sys

import common as C
from sporadic_bg import catalogues as CAT


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def source_of(cat):
    if cat == "cams":
        return os.environ["CAMS_RAW"]
    if cat == "gmn2025":
        return os.environ["GMN2025_FILE"]
    return os.environ["GMN_ALL"]


def build(cat):
    os.makedirs(C.DATA, exist_ok=True)
    out = os.path.join(C.DATA, "%s.csv" % cat)
    if os.path.exists(out):
        print(cat, "exists", flush=True)
        return
    src = source_of(cat)
    if cat == "cams":
        d = CAT.clean_cams(src)
        assert len(d) == 58029, len(d)
        rep = dict(catalogue=len(d))
    else:
        d, rep = CAT.clean_gmn(src, years=[cat[3:]])
    rep["source"] = src
    C.dump(rep, C.out("dedup_%s.json" % cat))
    tmp = out + ".tmp"
    d.to_csv(tmp, index=False)
    os.replace(tmp, out)
    srcs_path = os.path.join(C.DATA, "sources.json")
    srcs = json.load(open(srcs_path)) if os.path.exists(srcs_path) else {}
    srcs[cat] = dict(file=src, sha256=sha256(src), rows=len(d))
    C.dump(srcs, srcs_path)
    print("%s: %d orbits%s" % (cat, len(d), "" if cat == "cams" else
          " (twin pairs %d, by chance %d; removed %d duplicates, %d twins of shower trajectories)"
          % (rep["pairs"], rep["chance_pairs_shift_1000s"], rep["removed_as_duplicates"],
             rep["removed_as_twins_of_shower_trajectories"])), flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        build(c)
