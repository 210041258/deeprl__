#!/usr/bin/env python3
"""Build SUMO XML files for the 6-intersection benchmark network.

Network layout, traffic dynamics, and turning matrix follow:

    Ye, Bao-Lin, et al. "A hierarchical model predictive control approach for
    signal splits optimization in large-scale urban road networks."
    IEEE Transactions on Intelligent Transportation Systems 17.8
    = turning matrix:    Table II
    = simulation setup:  Section V

Usage:
    python build_file.py          # writes *.xml to the current directory
"""
from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Geometry and network parameters (metres, m/s)
# ---------------------------------------------------------------------------
SPEED_LIMIT = 20.0        # ~72 km/h urban arterial
L0 = 200.0
L1 = 400.0
L0_END = 75.0
L2 = L0 / np.sqrt(2)
L2_END = L0_END / np.sqrt(2)

FLOW_MULTIPLIER = 1.0
NUM_CAR_HOURLY = 1000     # rate used for the route-based flows in exp.raw.rou.xml


# ---------------------------------------------------------------------------
# Nodes: (id, x, y, kind)
# ---------------------------------------------------------------------------
NODES: List[Tuple[str, float, float, str]] = [
    ("nt1", 0.0, 0.0, "traffic_light"),
    ("nt2", L1, 0.0, "traffic_light"),
    ("nt3", L1, L0, "traffic_light"),
    ("nt4", L1, L1, "traffic_light"),
    ("nt5", L0, L1, "traffic_light"),
    ("nt6", 0.0, L1, "traffic_light"),
    ("np1", 0.0, -L0_END, "priority"),
    ("np2", -L2_END, -L2_END, "priority"),
    ("np3", -L0_END, 0.0, "priority"),
    ("np4", L0_END + L1, 0.0, "priority"),
    ("np5", L1, -L0_END, "priority"),
    ("np6", L0_END + L1, L0, "priority"),
    ("np8", L0_END + L1, L1, "priority"),
    ("np9", L1, L0_END + L1, "priority"),
    ("np11", L0, L0_END + L1, "priority"),
    ("np12", -L0_END, L1, "priority"),
    ("np13", 0.0, L0_END + L1, "priority"),
    ("npc", L2, L2, "priority"),
]


# ---------------------------------------------------------------------------
# Edges: (from, to)
# ---------------------------------------------------------------------------
SOURCE_EDGE_PAIRS: List[Tuple[str, str]] = [
    ("np1", "nt1"), ("np2", "nt1"), ("np3", "nt1"),
    ("np8", "nt4"), ("np9", "nt4"),
]
NETWORK_EDGE_PAIRS: List[Tuple[str, str]] = [
    ("nt1", "nt2"), ("nt1", "npc"), ("nt1", "nt6"),
    ("npc", "nt3"), ("npc", "nt5"), ("nt5", "nt6"),
    ("nt4", "nt3"), ("nt4", "nt5"), ("nt3", "nt2"),
]
SINK_EDGE_PAIRS: List[Tuple[str, str]] = [
    ("nt6", "np12"), ("nt6", "np13"),
    ("nt2", "np4"), ("nt2", "np5"),
    ("nt5", "np11"), ("nt3", "np6"),
]
ALL_EDGE_PAIRS = SOURCE_EDGE_PAIRS + NETWORK_EDGE_PAIRS + SINK_EDGE_PAIRS


# ---------------------------------------------------------------------------
# Connections: (from_edge_pair, to_edge_pair); the shared node joins them.
# Same set as the original file so exp.net.xml stays compatible.
# ---------------------------------------------------------------------------
CONNECTIONS: List[Tuple[Tuple[str, str], Tuple[str, str]]] = [
    # nt1
    (("np1", "nt1"), ("nt1", "nt2")), (("np1", "nt1"), ("nt1", "nt6")), (("np1", "nt1"), ("nt1", "npc")),
    (("np2", "nt1"), ("nt1", "nt2")), (("np2", "nt1"), ("nt1", "nt6")), (("np2", "nt1"), ("nt1", "npc")),
    (("np3", "nt1"), ("nt1", "nt2")), (("np3", "nt1"), ("nt1", "nt6")), (("np3", "nt1"), ("nt1", "npc")),
    # nt4
    (("np8", "nt4"), ("nt4", "nt3")), (("np8", "nt4"), ("nt4", "nt5")),
    (("np9", "nt4"), ("nt4", "nt3")), (("np9", "nt4"), ("nt4", "nt5")),
    # npc
    (("nt1", "npc"), ("npc", "nt3")), (("nt1", "npc"), ("npc", "nt5")),
    # nt2
    (("nt1", "nt2"), ("nt2", "np4")), (("nt1", "nt2"), ("nt2", "np5")),
    (("nt3", "nt2"), ("nt2", "np4")), (("nt3", "nt2"), ("nt2", "np5")),
    # nt6
    (("nt1", "nt6"), ("nt6", "np12")), (("nt1", "nt6"), ("nt6", "np13")),
    (("nt5", "nt6"), ("nt6", "np12")), (("nt5", "nt6"), ("nt6", "np13")),
    # nt3
    (("npc", "nt3"), ("nt3", "np6")), (("npc", "nt3"), ("nt3", "nt2")),
    (("nt4", "nt3"), ("nt3", "np6")), (("nt4", "nt3"), ("nt3", "nt2")),
    # nt5
    (("npc", "nt5"), ("nt5", "np11")), (("npc", "nt5"), ("nt5", "nt6")),
    (("nt4", "nt5"), ("nt5", "np11")), (("nt4", "nt5"), ("nt5", "nt6")),
]


# ---------------------------------------------------------------------------
# Demand
# ---------------------------------------------------------------------------
# 2-hour run, 12 x 600 s blocks, veh/h per source link (np1..np3, np8, np9).
#
# Realism note (see report):
#   * Magnitudes (50-1000 veh/h) are plausible for a single-lane urban
#     arterial at 72 km/h; the 800-1000 veh/h entries are realistic peaks.
#   * The shape is a stress profile, NOT a commuter curve: block-to-block
#     swings of 400-600 veh/h do not happen on a real road.  The original
#     commented-out 5x12 array has a smooth mid-run peak and is closer to
#     real demand if you want realistic scenarios.
DEMAND: List[List[int]] = [
    [500, 100, 700, 800, 550, 550, 100, 200, 250, 250, 400, 800],
    [600, 700, 100, 200,  50, 100, 1000, 500, 450, 150, 400, 200],
    [100, 400, 400, 200, 600, 550, 100, 500, 500, 800, 400, 200],
    [100, 200, 300, 300, 300, 400, 600, 600, 800, 500, 400, 300],
    [600, 400, 400, 600, 800, 400, 300, 300, 300, 200, 250, 250],
]

# 6 x 1200 s blocks: which 3 of the 10 OD routes are active in each block.
ROUTE_BLOCKS: List[Tuple[int, ...]] = [
    (3, 4, 5), (0, 3, 4), (1, 2, 5), (4, 5, 9), (5, 6, 9), (4, 7, 8),
]

ROUTES: List[str] = [
    "nt1_npc npc_nt5 nt5_np11",
    "nt1_npc npc_nt5 nt5_nt6 nt6_np12",
    "nt4_nt5 nt5_np11",
    "nt4_nt5 nt5_nt6 nt6_np12",
    "nt1_nt2 nt2_np4",
    "nt1_nt6 nt6_np13",
    "nt1_npc npc_nt3 nt3_np6",
    "nt1_npc npc_nt3 nt3_nt2 nt2_np5",
    "nt4_nt3 nt3_np6",
    "nt4_nt3 nt3_nt2 nt2_np5",
]

# Turning probabilities (paper Table II).
TURNS: dict[str, Tuple[List[str], List[float]]] = {
    "np1_nt1": (["nt1_nt2", "nt1_nt6", "nt1_npc"], [0.20, 0.50, 0.30]),
    "np2_nt1": (["nt1_nt2", "nt1_nt6", "nt1_npc"], [0.15, 0.15, 0.70]),
    "np3_nt1": (["nt1_nt2", "nt1_nt6", "nt1_npc"], [0.50, 0.15, 0.35]),
    "np8_nt4": (["nt4_nt3", "nt4_nt5"], [0.40, 0.60]),
    "np9_nt4": (["nt4_nt3", "nt4_nt5"], [0.60, 0.40]),
    "nt3_nt2": (["nt2_np5"], [1.0]),
    "nt1_nt2": (["nt2_np4"], [1.0]),
    "nt5_nt6": (["nt6_np12"], [1.0]),
    "nt1_nt6": (["nt6_np13"], [1.0]),
    "npc_nt3": (["nt3_nt2", "nt3_np6"], [0.30, 0.70]),
    "npc_nt5": (["nt5_nt6", "nt5_np11"], [0.30, 0.70]),
}

# Weights used to derive the npc turning split from incoming demand.
NPC_WEIGHTS = np.array([[0.15, 0.15], [0.35, 0.35], [0.15, 0.20]])

# Static signal plan: 30 s green + 3 s yellow per phase.
PHASE_DURATION = (30, 3)
THREE_PHASE_STATES = ["GGGrrrrrr", "yyyrrrrrr", "rrrGGGrrr",
                      "rrryyyrrr", "rrrrrrGGG", "rrrrrryyy"]
TWO_PHASE_STATES = ["GGrr", "yyrr", "rrGG", "rryy"]


# ---------------------------------------------------------------------------
# XML serializers
# ---------------------------------------------------------------------------
def output_nodes() -> str:
    parts = ["<nodes>\n"]
    for node_id, x, y, kind in NODES:
        parts.append(f'  <node id="{node_id}" x="{x:.2f}" y="{y:.2f}" type="{kind}"/>\n')
    parts.append("</nodes>\n")
    return "".join(parts)


def output_road_types() -> str:
    return (
        "<types>\n"
        f'  <type id="a" numLanes="1" speed="{SPEED_LIMIT:.2f}"/>\n'
        "</types>\n"
    )


def output_edges() -> str:
    parts = ["<edges>\n"]
    for src, dst in ALL_EDGE_PAIRS:
        parts.append(f'  <edge id="{src}_{dst}" from="{src}" to="{dst}" type="a"/>\n')
    parts.append("</edges>\n")
    return "".join(parts)


def output_connections() -> str:
    parts = ["<connections>\n"]
    for (src, mid), (_, dst) in CONNECTIONS:
        parts.append(
            f'  <connection from="{src}_{mid}" to="{mid}_{dst}" '
            f'fromLane="0" toLane="0"/>\n'
        )
    parts.append("</connections>\n")
    return "".join(parts)


def output_tls() -> str:
    parts = ["<additional>\n"]

    parts.append('  <tlLogic id="nt1" programID="0" offset="0" type="static">\n')
    for k, state in enumerate(THREE_PHASE_STATES):
        parts.append(f'    <phase duration="{PHASE_DURATION[k % 2]}" state="{state}"/>\n')
    parts.append("  </tlLogic>\n")

    for i in range(2, 7):
        parts.append(f'  <tlLogic id="nt{i}" programID="0" offset="0" type="static">\n')
        for k, state in enumerate(TWO_PHASE_STATES):
            parts.append(f'    <phase duration="{PHASE_DURATION[k % 2]}" state="{state}"/>\n')
        parts.append("  </tlLogic>\n")

    parts.append("</additional>\n")
    return "".join(parts)


def output_netconfig() -> str:
    return (
        "<configuration>\n  <input>\n"
        '    <edge-files value="exp.edg.xml"/>\n'
        '    <node-files value="exp.nod.xml"/>\n'
        '    <type-files value="exp.typ.xml"/>\n'
        '    <tllogic-files value="exp.tll.xml"/>\n'
        '    <connection-files value="exp.con.xml"/>\n'
        "  </input>\n  <output>\n"
        '    <output-file value="exp.net.xml"/>\n'
        "  </output>\n</configuration>\n"
    )


def output_flows(num_car_hourly: int) -> str:
    """Build exp.raw.rou.xml (route and per-link flows)."""
    prob = num_car_hourly / 3600.0
    parts = [
        "<routes>\n",
        '  <vType id="type1" length="5" accel="5" decel="10"/>\n',
    ]

    for block1200 in range(6):
        t_begin = block1200 * 1200
        t_end = t_begin + 1200

        # Route-based flows (OD pairs) for this 1200 s block.
        for route_idx in ROUTE_BLOCKS[block1200]:
            parts.append(
                f'  <flow id="mf_{route_idx}_{block1200}" '
                f'departPos="random_free" begin="{t_begin}" end="{t_end}" '
                f'probability="{prob:.2f}" type="type1">\n'
                f'    <route edges="{ROUTES[route_idx]}"/>\n'
                f"  </flow>\n"
            )

        # Per-link demand for the two 600 s sub-blocks.
        for sub in (block1200 * 2, block1200 * 2 + 1):
            t_begin = sub * 600
            t_end = t_begin + 600
            for link_idx, (src, dst) in enumerate(SOURCE_EDGE_PAIRS):
                vph = int(DEMAND[link_idx][sub] * FLOW_MULTIPLIER)
                parts.append(
                    f'  <flow id="f_{link_idx}_{sub}" '
                    f'from="{src}_{dst}" begin="{t_begin}" end="{t_end}" '
                    f'vehsPerHour="{vph}" type="type1"/>\n'
                )

    parts.append("</routes>\n")
    return "".join(parts)


def _turn_xml(from_edge: str, to_edges: Sequence[str], probs: Sequence[float]) -> str:
    parts = [f'    <fromEdge id="{from_edge}">\n']
    for edge, prob in zip(to_edges, probs):
        parts.append(f'      <toEdge id="{edge}" probability="{prob:.2f}"/>\n')
    parts.append("    </fromEdge>\n")
    return "".join(parts)


def output_turns() -> str:
    parts = ['<turns>\n  <interval begin="0" end="7200">\n']
    for from_edge, (to_edges, probs) in TURNS.items():
        parts.append(_turn_xml(from_edge, to_edges, probs))
    parts.append("  </interval>\n")

    # npc turning split is estimated from incoming demand (rows 0-2).
    npc_from = "nt1_npc"
    npc_to = ["npc_nt3", "npc_nt5"]
    demand_head = np.asarray(DEMAND[:3], dtype=float)
    for block600 in range(12):
        t_begin = block600 * 600
        t_end = t_begin + 600
        weights = NPC_WEIGHTS * demand_head[:, block600:block600 + 1]
        probs = weights.sum(axis=0)
        probs = probs / probs.sum()
        parts.append(f'  <interval begin="{t_begin}" end="{t_end}">\n')
        parts.append(_turn_xml(npc_from, npc_to, probs.tolist()))
        parts.append("  </interval>\n")

    sink_edges = " ".join(f"{s}_{d}" for s, d in SINK_EDGE_PAIRS)
    parts.append(f'  <sink edges="{sink_edges}"/>\n')
    parts.append("</turns>\n")
    return "".join(parts)


def output_ild() -> str:
    parts = ["<additional>\n"]
    for src, dst in SOURCE_EDGE_PAIRS + NETWORK_EDGE_PAIRS:
        edge = f"{src}_{dst}"
        parts.append(
            f'  <laneAreaDetector file="ild.out" freq="1" id="{edge}_0" '
            f'lane="{edge}_0" pos="-50" endPos="-1"/>\n'
        )
    parts.append("</additional>\n")
    return "".join(parts)


def output_config(thread: Optional[int] = None) -> str:
    out_file = "exp.rou.xml" if thread is None else f"exp_{int(thread)}.rou.xml"
    return (
        "<configuration>\n  <input>\n"
        '    <net-file value="exp.net.xml"/>\n'
        f'    <route-files value="{out_file}"/>\n'
        '    <additional-files value="exp.add.xml"/>\n'
        "  </input>\n  <time>\n"
        '    <begin value="0"/>\n'
        '    <end value="7200"/>\n'
        "  </time>\n</configuration>\n"
    )


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------
def _write(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _join(base: Optional[str], name: str) -> str:
    return name if base is None else os.path.join(base, name)


def _run(cmd: List[str]) -> None:
    """Run a SUMO tool, surfacing its error on failure."""
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Required SUMO tool {cmd[0]!r} was not found on PATH."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"{cmd[0]} failed with exit code {exc.returncode}."
        ) from exc


# ---------------------------------------------------------------------------
# Route generation via jtrrouter
# ---------------------------------------------------------------------------
def gen_rou_file(seed=None, thread=None, path=None, num_car_hourly: int = 0) -> str:
    """Generate one worker's route file. Returns the .sumocfg path."""
    out_file = "exp.rou.xml" if thread is None else f"exp_{int(thread)}.rou.xml"
    flow_file = (
        "exp.raw.rou.xml" if thread is None else f"exp_{int(thread)}.raw.rou.xml"
    )

    raw_path = _join(path, flow_file)
    _write(raw_path, output_flows(num_car_hourly))

    cmd = [
        "jtrrouter",
        "-r", raw_path,
        "-t", _join(path, "exp.turns.xml"),
        "-n", _join(path, "exp.net.xml"),
        "-o", _join(path, out_file),
    ]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    _run(cmd)

    # Strip the browser-friendly root attributes jtrrouter adds.
    route_path = _join(path, out_file)
    tree = ET.ElementTree(file=route_path)
    tree.getroot().attrib = {}
    tree.write(route_path)

    sumocfg = _join(path, f"exp_{thread}.sumocfg")
    _write(sumocfg, output_config(thread=thread))
    return sumocfg


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
def _self_check() -> None:
    """Validate XML well-formedness and turning-probability sums."""
    for name, xml_str in [
        ("nodes", output_nodes()),
        ("types", output_road_types()),
        ("edges", output_edges()),
        ("connections", output_connections()),
        ("tls", output_tls()),
        ("netccfg", output_netconfig()),
        ("flows", output_flows(NUM_CAR_HOURLY)),
        ("turns", output_turns()),
        ("ild", output_ild()),
        ("config", output_config()),
    ]:
        ET.fromstring(xml_str)  # raises ParseError on malformed XML
        _ = name

    for from_edge, (_, probs) in TURNS.items():
        if abs(sum(probs) - 1.0) > 1e-6:
            raise AssertionError(
                f"turn probabilities for {from_edge} sum to {sum(probs)}"
            )

    print(
        f"ok: {len(NODES)} nodes, {len(ALL_EDGE_PAIRS)} edges, "
        f"{len(CONNECTIONS)} connections, {len(TURNS)} turn tables"
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------
def main(path: str = ".") -> None:
    _write(_join(path, "exp.nod.xml"), output_nodes())
    _write(_join(path, "exp.typ.xml"), output_road_types())
    _write(_join(path, "exp.edg.xml"), output_edges())
    _write(_join(path, "exp.con.xml"), output_connections())
    _write(_join(path, "exp.tll.xml"), output_tls())
    _write(_join(path, "exp.netccfg"), output_netconfig())

    _run(["netconvert", "-c", _join(path, "exp.netccfg")])

    _write(_join(path, "exp.raw.rou.xml"), output_flows(num_car_hourly=NUM_CAR_HOURLY))
    _write(_join(path, "exp.turns.xml"), output_turns())

    _run([
        "jtrrouter",
        "-t", _join(path, "exp.turns.xml"),
        "-n", _join(path, "exp.net.xml"),
        "-r", _join(path, "exp.raw.rou.xml"),
        "-o", _join(path, "exp.rou.xml"),
    ])

    _write(_join(path, "exp.add.xml"), output_ild())
    _write(_join(path, "exp.sumocfg"), output_config())


if __name__ == "__main__":
    try:
        _self_check()
        main()
    except (AssertionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
