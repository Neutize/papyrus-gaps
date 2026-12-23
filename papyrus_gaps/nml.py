"""Read simple NML chains. Export separate review trees, never mutate the source."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from defusedxml import ElementTree as safe_et

MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Scene:
    paths: list[np.ndarray]
    origin: np.ndarray
    size: np.ndarray
    pitch: float
    unit: str
    dataset: str
    excluded: int = 0


def read_nml(source: bytes, box_index: int = 0) -> Scene:
    """Use coordinates in full-resolution XYZ voxels and one selected bounding box."""
    if len(source) > MAX_BYTES:
        raise ValueError("NML exceeds 64 MiB")
    root = safe_et.fromstring(source, forbid_dtd=True)
    params = root.find("parameters")
    if params is None:
        raise ValueError("The NML has no parameters")
    pitch = params.find("scale")
    boxes = params.findall("userBoundingBox")
    if not 0 <= box_index < len(boxes) or pitch is None:
        raise ValueError(
            "Include a scale and choose an existing zero-based bounding box"
        )
    box = boxes[box_index]
    spacing = np.array([float(pitch.attrib[k]) for k in "xyz"])
    if (
        not np.isfinite(spacing).all()
        or min(spacing) <= 0
        or not np.allclose(spacing, spacing[0])
    ):
        raise ValueError("Only positive isotropic voxels are supported")
    offset = params.find("offset")
    if offset is not None and any(float(offset.get(k, "0")) != 0 for k in "xyz"):
        raise ValueError("Apply the NML offset to the coordinates first")
    origin = np.array([int(box.attrib["topLeft" + k]) for k in "XYZ"])
    size = np.array([int(box.attrib[k]) for k in ("width", "height", "depth")])
    if np.any(size <= 0) or np.any(size > 1024) or int(size.prod()) > 512**3:
        raise ValueError(
            "Choose a positive ROI of at most 512 cubed voxels, at most 1024 along an axis"
        )
    experiment = params.find("experiment")
    name = experiment.get("name") if experiment is not None else None
    paths = []
    excluded = 0
    for tree in root.findall("thing"):
        nodes = tree.findall("nodes/node")
        vertices = {
            v.attrib["id"]: np.array([float(v.attrib[k]) for k in "xyz"]) for v in nodes
        }
        if len(nodes) != len(vertices) or any(
            not np.isfinite(p).all() for p in vertices.values()
        ):
            raise ValueError("Invalid or duplicate NML node in a tree")
        adjacent = {k: set() for k in vertices}
        for edge in tree.findall("edges/edge"):
            a, b = edge.attrib["source"], edge.attrib["target"]
            if a not in adjacent or b not in adjacent or a == b or b in adjacent[a]:
                raise ValueError("Invalid or duplicate edge in NML")
            adjacent[a].add(b)
            adjacent[b].add(a)
        ends = [v for v, u in adjacent.items() if len(u) == 1]
        if len(ends) != 2 or any(
            len(neighbors) != 2 for k, neighbors in adjacent.items() if k not in ends
        ):
            excluded += 1
            continue
        head = min(ends, key=lambda k: tuple(vertices[k]))
        chain = []
        prev = None
        while head is not None:
            chain.append(vertices[head])
            nxt = next((k for k in adjacent[head] if k != prev), None)
            prev, head = head, nxt
        if len(chain) != len(vertices):
            excluded += 1
            continue
        path = np.array(chain)
        distinct = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1.0e-7]
        if distinct.sum() < 2:
            excluded += 1
            continue
        paths.append(path[distinct])
    return Scene(
        paths,
        origin,
        size,
        float(spacing[0]),
        pitch.get("unit", "nanometer"),
        name or "review",
        excluded,
    )


def overlay(scene: Scene, trees: list[tuple[str, np.ndarray]]) -> bytes:
    """Return a new overlay. Retain only the dataset name, voxel scale and chosen ROI."""
    root = ET.Element("things")
    meta = ET.SubElement(root, "parameters")
    ET.SubElement(meta, "experiment", name=scene.dataset)
    ET.SubElement(
        meta, "scale", unit=scene.unit, **{k: str(scene.pitch) for k in "xyz"}
    )
    ET.SubElement(meta, "offset", x="0", y="0", z="0")
    starts = {"topLeft" + k: str(x) for k, x in zip("XYZ", scene.origin, strict=True)}
    dims = {
        k: str(x) for k, x in zip(("width", "height", "depth"), scene.size, strict=True)
    }
    ET.SubElement(
        meta,
        "userBoundingBox",
        id="1",
        name="Review area",
        isVisible="true",
        **starts,
        **dims,
    )
    number = 1
    for ordinal, (label, line) in enumerate(trees, 1):
        if not np.isfinite(line).all():
            raise ValueError("Non-finite path")
        points = np.rint(line).astype(np.int64)
        pts = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
        if len(pts) < 2:
            raise ValueError("A review line must have two distinct points")
        if (pts < scene.origin).any() or (pts >= scene.origin + scene.size).any():
            raise ValueError("Review line leaves the selected ROI")
        tree = ET.SubElement(root, "thing", id=str(ordinal), name=label, type="NORMAL")
        for k, c in zip("rgba", (1, 0.65, 0.04, 1), strict=True):
            tree.set("color." + k, str(c))
        nodes = ET.SubElement(tree, "nodes")
        edges = ET.SubElement(tree, "edges")
        for i, point in enumerate(pts):
            xyz = {k: str(v) for k, v in zip("xyz", point, strict=True)}
            ET.SubElement(
                nodes,
                "node",
                id=str(number),
                radius="1.0",
                time="0",
                inVp="0",
                inMag="1",
                rotX="0",
                rotY="0",
                rotZ="0",
                bitDepth="8",
                interpolation="false",
                **xyz,
            )
            if i:
                ET.SubElement(edges, "edge", source=str(number - 1), target=str(number))
            number += 1
    for name in ("branchpoints", "comments", "groups"):
        ET.SubElement(root, name)
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def load_scene(path: Path, box_index=0) -> Scene:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("NML exceeds 64 MiB")
    return read_nml(path.read_bytes(), box_index)
