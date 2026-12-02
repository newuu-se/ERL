"""
The speed plan of an evaluated trip, one row per 50 m of track, for a driver to follow.

Reads results/<trip>/action_profile[_stochastic].csv (rl/evaluate.py: one row per simulated
second) and writes results/<trip>/speed_plan_50m[_stochastic].csv with, for every 50 m from
departure:

  from_m, to_m       the stretch of track (distance from the departure station)
  clock_in           when the simulated train reached from_m (h:mm:ss after departure);
  time_in_s          the same in seconds
  limit_kmh          the lowest speed limit on the stretch
  target_pct         the policy's target at from_m, % of the speed limit there ("coast" = it
                     chose to coast). The policy picks a new target every 15 s.
  target_kmh         that target as a speed: target_pct × the limit at from_m
  mode               "drive": power up to the target and hold it (the simulator's driver
                     picked the notch); "coast": throttle off, because the train was faster
                     than its target (floor rule) or the policy chose to coast. More than
                     half of the stretch's seconds decide. Braking for a lower limit or a
                     station happens in either mode.
  speed_in_kmh,      the simulated train's speed when it entered and left the stretch:
  speed_out_kmh      the speed to be at on the real train at these points
  stop               1 if the train stood still on the stretch (a station stop)
  energy_kwh         energy consumed on the stretch (regeneration not subtracted)
  grade_perc         the track's grade on the stretch, % in the direction of travel (+ uphill),
                     averaged over its length
  curvature_perc     the track's curvature on the stretch as NeTrainSim takes it, % = 100 / curve
                     radius in m (0 = straight), averaged over its length

Positions between two simulated seconds are interpolated linearly. Grade and curvature come
from the route's links file (LINK_FILE, and TRAIN_FILE / TRAIN_RETURN_FILE for the trip's end
nodes, from the environment or the project's .env), mapped onto the trip's distance.

With --xlsx it writes both trips into one Excel workbook instead, results/speed_plan_50m.xlsx:
a sheet per trip (time, distance, speed limit, the model's chosen speed, energy spent on the
stretch, the train's speed, drive/coast, grade, curvature) and an energy total. It needs
openpyxl (pip install openpyxl), which the rest of the project does not.

Usage:
    python rl/speed_plan.py                    # forward trip, mean actions (the evaluated policy)
    python rl/speed_plan.py --return-trip      # B→A trip
    python rl/speed_plan.py --stochastic       # the sampled-actions trip instead
    python rl/speed_plan.py --bin 100          # 100 m stretches
    python rl/speed_plan.py --xlsx             # both trips → results/speed_plan_50m.xlsx
"""

import argparse
import bisect
import csv
import json
import os
import re
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "..", "results")
TRIPS = ("forward", "return")

FIELDS = ["from_m", "to_m", "clock_in", "time_in_s", "limit_kmh", "target_pct", "target_kmh", "mode",
          "speed_in_kmh", "speed_out_kmh", "stop", "energy_kwh", "grade_perc", "curvature_perc"]


def clock(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def setting(name: str) -> str:
    """A route-file setting: the environment first, then the project's .env (as train_env.py's
    load_dotenv does)."""
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.join(HERE, "..", ".env")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() == name:
                    return value.strip().strip("\"'")
    raise SystemExit(f"{name} is not set (environment or .env)")


def track(trip: str) -> tuple:
    """The trip's track as (link start, link end, grade, curvature) in the trip's own distance from
    departure, grade signed in the direction of travel. The links file lists the route's links in
    order (as rl/evaluate.py's load_route_xy reads it); a link's grade is stored from its from-node
    to its to-node and reverses the other way (NetLink::setGrade). The trains file names the
    trip's first and last node."""
    with open(setting("LINK_FILE")) as f:
        f.readline()  # description
        f.readline()  # count / scales
        links = [p for p in (line.split() for line in f) if len(p) >= 8]
    chainage, node_at, grades, curves = [0.0], {int(links[0][1]): 0.0}, [], []
    for p in links:
        if int(p[1]) not in node_at or node_at[int(p[1])] != chainage[-1]:
            raise SystemExit(f"links file: link {p[0]} does not continue the route")
        chainage.append(chainage[-1] + float(p[3]))
        node_at[int(p[2])] = chainage[-1]
        grades.append(float(p[6]))
        curves.append(float(p[7]))
    with open(setting("TRAIN_RETURN_FILE" if trip == "return" else "TRAIN_FILE")) as f:
        f.readline()  # description
        f.readline()  # count
        path = f.readline().split()[1].split(",")
    a, b = node_at[int(path[0])], node_at[int(path[-1])]
    sign = 1.0 if b > a else -1.0
    segs = []
    for k in range(len(grades)):
        s0, s1 = sign * (chainage[k] - a), sign * (chainage[k + 1] - a)
        lo, hi = min(s0, s1), max(s0, s1)
        if hi > 0 and lo < abs(b - a):
            segs.append((lo, hi, sign * grades[k], curves[k]))
    segs.sort()
    return segs, abs(b - a)


def averaged(segs: list, lo: float, hi: float, k: int) -> float:
    """Length-weighted mean of field k (2 grade, 3 curvature) of the track between lo and hi."""
    i = max(bisect.bisect_right([s[0] for s in segs], lo) - 1, 0)
    total = weight = 0.0
    while i < len(segs) and segs[i][0] < hi:
        w = min(hi, segs[i][1]) - max(lo, segs[i][0])
        if w > 0:
            total, weight = total + w * segs[i][k], weight + w
        i += 1
    return total / weight if weight else 0.0


def build_plan(trip: str, stochastic: bool = False, bin_m: float = 50.0) -> tuple[list, dict]:
    """The plan rows of one evaluated trip, and the trip's totals from its profile."""
    suffix = "_stochastic" if stochastic else ""
    src = os.path.join(RESULTS_DIR, trip, f"action_profile{suffix}.csv")
    with open(src) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{src} is empty")

    # the departure (second 0: standing at 0 m) and then one row per simulated second
    t = [0.0] + [float(r["time_s"]) for r in rows]
    x = [0.0] + [float(r["position_m"]) for r in rows]
    v = [0.0] + [float(r["speed_mps"]) for r in rows]
    e = [0.0] + [float(r["energy_consumed_kwh_cum"]) for r in rows]
    if any(b < a for a, b in zip(x, x[1:])):
        raise SystemExit(f"{src}: position goes backwards")

    def at(pos: float, series: list) -> float:
        """The series' value when the train reached pos (linear between seconds)."""
        i = bisect.bisect_left(x, pos)
        if i == 0:
            return series[0]
        if i >= len(x):
            return series[-1]
        f = (pos - x[i - 1]) / (x[i] - x[i - 1])
        return series[i - 1] + f * (series[i] - series[i - 1])

    def row_at(pos: float) -> dict:
        """The simulated second that carried the train across pos (its target was in effect)."""
        i = min(max(bisect.bisect_left(x, pos), 1), len(x) - 1)
        return rows[i - 1]

    end = x[-1]
    segs, length = track(trip)
    if abs(length - end) > 1.0:  # the route files must be the ones the trip was driven on
        raise SystemExit(f"{trip}: the links file's route is {length:.1f} m, the evaluated trip {end:.1f} m")
    out, start = [], 0.0
    while start < end - 1e-6:
        stop_at = min(start + bin_m, end)
        first = row_at(start)
        lo = bisect.bisect_left(x, start)
        hi = bisect.bisect_left(x, stop_at)
        inside = rows[max(lo - 1, 0):max(hi - 1, lo)] or [first]  # the seconds spent on the stretch
        a = float(first["action"])
        limit = float(first["speed_limit_mps"])
        coast_share = sum(int(r["coasting"]) for r in inside) / len(inside)
        out.append({
            "from_m": round(start),
            "to_m": round(stop_at),
            "clock_in": clock(at(start, t)),
            "time_in_s": round(at(start, t)),
            "limit_kmh": round(min(float(r["speed_limit_mps"]) for r in inside + [first]) * 3.6, 1),
            "target_pct": "coast" if a == 0.0 else round(100 * a, 1),
            "target_kmh": 0.0 if a == 0.0 else round(a * limit * 3.6, 1),
            "mode": "coast" if coast_share > 0.5 else "drive",
            "speed_in_kmh": round(at(start, v) * 3.6, 1),
            "speed_out_kmh": round(at(stop_at, v) * 3.6, 1),
            "stop": int(any(float(r["speed_mps"]) < 0.01 for r in inside)),
            "energy_kwh": round(at(stop_at, e) - at(start, e), 3),
            "grade_perc": round(averaged(segs, start, stop_at, 2), 3),
            "curvature_perc": round(averaged(segs, start, stop_at, 3), 3),
        })
        start = stop_at
    return out, {"src": src, "arrival_s": t[-1], "energy_kwh": e[-1], "distance_m": end}


def write_csv(trip: str, stochastic: bool, bin_m: float) -> None:
    out, info = build_plan(trip, stochastic, bin_m)
    suffix = "_stochastic" if stochastic else ""
    dst = os.path.join(RESULTS_DIR, trip, f"speed_plan_{bin_m:g}m{suffix}.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    drive = sum(r["mode"] == "drive" for r in out)
    print(f"{trip} trip ({'sampled' if stochastic else 'mean'} actions): {len(out)} stretches of {bin_m:g} m, "
          f"{drive} drive / {len(out) - drive} coast, {sum(r['stop'] for r in out)} with a stop, "
          f"arrival {clock(info['arrival_s'])}, {sum(r['energy_kwh'] for r in out):.1f} kWh "
          f"(profile: {info['energy_kwh']:.1f} kWh)")
    print(f"→ {os.path.relpath(dst)}")


def write_xlsx(stochastic: bool, bin_m: float) -> None:
    """Both trips in one workbook, a sheet per trip. The energy total is a formula; its value is
    also stored in the file (computed here the same way), so viewers that do not calculate show it."""
    try:
        from openpyxl import Workbook
        from openpyxl.comments import Comment
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise SystemExit("--xlsx needs openpyxl: pip install openpyxl")

    suffix = "_stochastic" if stochastic else ""
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head_fill = PatternFill("solid", fgColor="EEF0F3")
    head_line = Border(bottom=Side(style="thin", color="9AA0A8"))
    wb = Workbook()
    cached = {}  # (sheet, cell) -> the value its formula computes

    def put(ws, cell, value, fmt=None, f=font):
        ws[cell] = value
        ws[cell].font = f
        if fmt:
            ws[cell].number_format = fmt

    def formula(ws, cell, text, value, fmt=None, f=font):
        put(ws, cell, text, fmt, f)
        cached[(ws.title, cell)] = value

    # (header, column width, number format, comment)
    cols = [
        ("Time (h:mm:ss)", 15, "[h]:mm:ss", "Time after departure when the simulated train reached this distance."),
        ("Distance (m)", 13, "#,##0", "Distance from the departure station. Each row is the 50 m of track starting here "
                                      "(the last row is shorter: it ends at the arrival station)."),
        ("Speed limit (km/h)", 17, "0.0", "The lowest speed limit on this 50 m."),
        ("Model's chosen speed (km/h)", 26, "0.0",
         "The continuous model's target here: its chosen share of the speed limit × the limit. It is a lower bound "
         "(floor rule): below it the train powers up to it; above it the train coasts. The model picks a new target "
         "every 15 s, so several rows share one target."),
        ("Energy spent (kWh)", 18, "0.000", "Energy drawn by the train on this 50 m. Regenerated energy (braking) "
                                            "is not subtracted, so it is never negative; 0 where the train coasted or "
                                            "braked the whole 50 m."),
        ("Train speed (km/h)", 18, "0.0", "The simulated train's speed when it reached this distance: the speed to be "
                                          "at here. When coasting it is above the chosen speed."),
        ("Drive / coast", 13, None, "drive: power to the chosen speed and hold it. coast: throttle off, because the "
                                    "train was faster than the chosen speed. Braking for a lower limit or a station "
                                    "happens in either. More than half of the 50 m's seconds decide."),
        ("Grade (%)", 11, "0.000", "The track's grade on this 50 m, in % in the direction of travel: + uphill, "
                                   "- downhill (1 % = 1 m rise per 100 m). Averaged over the 50 m, from the route's "
                                   "links file."),
        ("Curvature (%)", 14, "0.000", "The track's curvature on this 50 m as NeTrainSim takes it: 100 / curve radius "
                                       "in m. 0 = straight; 0.500 = a 200 m radius curve. Averaged over the 50 m, from "
                                       "the route's links file."),
    ]
    infos = {}
    for n, trip in enumerate(TRIPS):
        out, info = build_plan(trip, stochastic, bin_m)
        infos[trip] = (out, info)
        ws = wb.active if n == 0 else wb.create_sheet()
        ws.title = trip.capitalize()
        for j, (name, width, _, note) in enumerate(cols, start=1):
            c = ws.cell(row=1, column=j, value=name)
            c.font, c.fill, c.border = bold, head_fill, head_line
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.comment = Comment(note, "speed_plan.py", width=320, height=120)
            ws.column_dimensions[get_column_letter(j)].width = width
        ws.row_dimensions[1].height = 30
        for i, r in enumerate(out, start=2):
            put(ws, f"A{i}", r["time_in_s"] / 86400, "[h]:mm:ss")
            put(ws, f"B{i}", r["from_m"], "#,##0")
            put(ws, f"C{i}", r["limit_kmh"], "0.0")
            put(ws, f"D{i}", r["target_kmh"], "0.0")
            put(ws, f"E{i}", r["energy_kwh"], "0.000")
            put(ws, f"F{i}", r["speed_in_kmh"], "0.0")
            put(ws, f"G{i}", r["mode"])
            put(ws, f"H{i}", r["grade_perc"], "0.000")
            put(ws, f"I{i}", r["curvature_perc"], "0.000")
        last = len(out) + 1
        tot = last + 1
        put(ws, f"A{tot}", "Total", f=bold)
        formula(ws, f"E{tot}", f"=SUM(E2:E{last})", round(sum(r["energy_kwh"] for r in out), 6), "0.000", bold)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:I{last}"

    summaries = {}  # the evaluation's totals, to check the sheets' sums against
    for trip in TRIPS:
        with open(os.path.join(RESULTS_DIR, trip, f"eval_summary{suffix}.json")) as f:
            summaries[trip] = json.load(f)

    dst = os.path.join(RESULTS_DIR, f"speed_plan_{bin_m:g}m{suffix}.xlsx")
    wb.calculation.fullCalcOnLoad = True  # Excel and others recalculate the formulas when opening
    wb.save(dst)
    _store_formula_values(dst, [ws.title for ws in wb.worksheets], cached)
    for trip in TRIPS:
        out, info = infos[trip]
        print(f"{trip}: {len(out)} rows, {sum(r['energy_kwh'] for r in out):.1f} kWh "
              f"(evaluation {summaries[trip]['energy_consumed_kwh']:.1f} kWh), arrival {clock(info['arrival_s'])}")
    print(f"→ {os.path.relpath(dst)}")


def _store_formula_values(path: str, sheets: list, cached: dict) -> None:
    """openpyxl saves formulas without their values (<v/>); put the values computed here in, so
    that viewers which do not calculate (previews, pandas) show them. Excel recalculates anyway."""
    with zipfile.ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    for n, title in enumerate(sheets, start=1):
        name = f"xl/worksheets/sheet{n}.xml"
        xml = parts[name].decode("utf-8")

        def fill(m):
            value = cached[(title, m.group(2))]
            return f"{m.group(1)}<v>{value!r}</v>" if isinstance(value, float) else f"{m.group(1)}<v>{value}</v>"

        xml, count = re.subn(r'(<c r="([A-Z]+\d+)"[^>]*><f>[^<]*</f>)<v\s*/>', fill, xml)
        expected = sum(1 for s, _ in cached if s == title)
        if count != expected:
            raise SystemExit(f"{name}: filled {count} formula values, expected {expected}")
        parts[name] = xml.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--return-trip", action="store_true", help="the B→A trip (results/return/)")
    p.add_argument("--stochastic", action="store_true", help="the sampled-actions trip")
    p.add_argument("--bin", type=float, default=50.0, help="stretch length in metres (default 50)")
    p.add_argument("--xlsx", action="store_true", help="both trips into one Excel workbook in results/")
    args = p.parse_args()
    if args.xlsx:
        write_xlsx(args.stochastic, args.bin)
    else:
        write_csv("return" if args.return_trip else "forward", args.stochastic, args.bin)


if __name__ == "__main__":
    main()
