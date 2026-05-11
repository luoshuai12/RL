#!/usr/bin/env python3
"""
Generate formation_scene.xml: a MuJoCo scene containing two Unitree Go2 robots.

The scene is built by duplicating the single-robot go2.xml model with unique
name prefixes, then merging both instances into a shared world with a floor.

Usage:
    python3 create_scene.py
"""

import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

GO2_XML = Path(__file__).parent / "models" / "go2" / "go2.xml"
SCENE_XML = Path(__file__).parent / "models" / "go2" / "formation_scene.xml"

# Initial [x, y, z] positions for each robot (set via freejoint qpos in keyframe)
ROBOT_POSES = [
    [0.0, 0.0, 0.27],   # robot1 – leader
    [-2.0, 0.0, 0.27],  # robot2 – follower
]

# ──────────────────────────────────────────────────────────────────────────────
# Prefixing helpers
# ──────────────────────────────────────────────────────────────────────────────

# Tags whose 'name' attribute identifies the element
_ID_TAGS = frozenset(
    {
        "body",
        "joint",
        "freejoint",
        "geom",
        "site",
        "camera",
        "light",
        "frame",
        "key",
    }
)

# Tags that are actuator elements (name + joint/site references)
_ACTUATOR_TAGS = frozenset(
    {
        "motor",
        "position",
        "velocity",
        "intvelocity",
        "damper",
        "cylinder",
        "muscle",
        "adhesion",
    }
)

# Attributes that reference shared assets – must NOT be prefixed
_SHARED_ATTRS = frozenset(
    {
        "mesh",
        "material",
        "class",
        "childclass",
        "type",
        "group",
        "condim",
        "priority",
        "friction",
        "solimp",
        "solref",
        "contype",
        "conaffinity",
        "axis",
        "range",
        "damping",
        "armature",
        "frictionloss",
        "ctrlrange",
        "rgba",
        "file",
    }
)


def _prefix_element(elem: ET.Element, prefix: str) -> None:
    """Add *prefix* to the name-identification attributes of a single element."""
    tag = elem.tag

    if tag in _ID_TAGS:
        if "name" in elem.attrib:
            elem.attrib["name"] = prefix + elem.attrib["name"]
        # freejoint has no name by default – give it one so MuJoCo can address it
        if tag == "freejoint" and "name" not in elem.attrib:
            elem.attrib["name"] = prefix + "root"

    elif tag in _ACTUATOR_TAGS:
        if "name" in elem.attrib:
            elem.attrib["name"] = prefix + elem.attrib["name"]
        for ref in ("joint", "site", "tendon", "cranksite", "slidersite"):
            if ref in elem.attrib:
                elem.attrib[ref] = prefix + elem.attrib[ref]

    elif tag == "exclude":
        for ref in ("body1", "body2"):
            if ref in elem.attrib:
                elem.attrib[ref] = prefix + elem.attrib[ref]

    # Sensor sub-elements
    elif tag in (
        "framepos",
        "framequat",
        "framelinvel",
        "frameangvel",
        "subtreecom",
        "subtreelinvel",
        "subtreeangmom",
        "accelerometer",
        "gyro",
        "magnetometer",
        "touch",
        "force",
        "torque",
        "jointpos",
        "jointvel",
        "actuatorfrc",
    ):
        if "name" in elem.attrib:
            elem.attrib["name"] = prefix + elem.attrib["name"]
        for ref in ("body", "site", "joint", "geom", "tendon"):
            if ref in elem.attrib:
                elem.attrib[ref] = prefix + elem.attrib[ref]


def _prefix_tree(root: ET.Element, prefix: str) -> None:
    """Recursively prefix all identifier attributes in *root* and its children."""
    _prefix_element(root, prefix)
    for child in root:
        _prefix_tree(child, prefix)


# ──────────────────────────────────────────────────────────────────────────────
# Scene assembly
# ──────────────────────────────────────────────────────────────────────────────


def _make_robot_instance(
    body_template: ET.Element,
    actuator_templates: list[ET.Element],
    prefix: str,
    pos: list[float],
) -> tuple[ET.Element, list[ET.Element]]:
    """
    Return a deep-copied (body, [actuators]) pair with all names prefixed.

    The body's initial XML *pos* is updated to *pos* so MuJoCo places it at
    the right location before the keyframe is applied.
    """
    body = deepcopy(body_template)
    body.set("pos", f"{pos[0]} {pos[1]} {pos[2]}")

    acts = [deepcopy(a) for a in actuator_templates]

    _prefix_tree(body, prefix)
    for a in acts:
        _prefix_tree(a, prefix)

    return body, acts


def generate_scene() -> None:
    """Parse go2.xml and write the two-robot formation_scene.xml."""
    tree = ET.parse(GO2_XML)
    root = tree.getroot()

    worldbody_src = root.find("worldbody")
    actuator_src = root.find("actuator")
    asset_src = root.find("asset")
    default_src = root.find("default")
    option_src = root.find("option")
    compiler_src = root.find("compiler")

    # Single robot body template (the <body name="base"> element)
    body_template = worldbody_src.find("body")
    actuator_templates = list(actuator_src)

    # ── Build scene root ──────────────────────────────────────────────────────
    scene = ET.Element("mujoco")
    scene.set("model", "go2_formation")

    # Compiler: meshdir relative to this XML file's location (models/go2/)
    compiler = deepcopy(compiler_src)
    compiler.set("meshdir", "assets")
    scene.append(compiler)

    if option_src is not None:
        scene.append(deepcopy(option_src))

    # Shared default classes (identical for both robots)
    if default_src is not None:
        scene.append(deepcopy(default_src))

    # Shared assets (meshes + materials reused by both robots)
    if asset_src is not None:
        scene.append(deepcopy(asset_src))

    # ── Worldbody ─────────────────────────────────────────────────────────────
    worldbody = ET.SubElement(scene, "worldbody")

    # Lighting
    ET.SubElement(
        worldbody,
        "light",
        diffuse=".8 .8 .8",
        specular=".2 .2 .2",
        pos="0 0 6",
        dir="0 0 -1",
        castshadow="false",
    )

    # Ground plane (at z = -0.05 so the home-keyframe pose sits just above it)
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 -0.05",
        size="0 0 0.05",
        rgba=".55 .65 .55 1",
        condim="3",
        friction="1 0.005 0.0001",
    )

    # ── Actuators ────────────────────────────────────────────────────────────
    actuator_section = ET.SubElement(scene, "actuator")

    # ── Keyframe data per robot ───────────────────────────────────────────────
    kf_qpos_parts: list[str] = []
    kf_ctrl_parts: list[str] = []

    prefixes = ["robot1_", "robot2_"]
    for prefix, pose in zip(prefixes, ROBOT_POSES):
        body, acts = _make_robot_instance(
            body_template, actuator_templates, prefix, pose
        )
        worldbody.append(body)
        for a in acts:
            actuator_section.append(a)

        # Keyframe: freejoint (x y z qw qx qy qz) + 12 leg joints
        kf_qpos_parts.append(
            f"{pose[0]} {pose[1]} {pose[2]} 1 0 0 0 "
            "0 0.9 -1.8  0 0.9 -1.8  0 0.9 -1.8  0 0.9 -1.8"
        )
        kf_ctrl_parts.append("0 0.9 -1.8  0 0.9 -1.8  0 0.9 -1.8  0 0.9 -1.8")

    # Combined keyframe (both robots at home)
    kf_section = ET.SubElement(scene, "keyframe")
    ET.SubElement(
        kf_section,
        "key",
        name="formation_home",
        qpos="  ".join(kf_qpos_parts),
        ctrl="  ".join(kf_ctrl_parts),
    )

    # ── Write ─────────────────────────────────────────────────────────────────
    out_tree = ET.ElementTree(scene)
    ET.indent(out_tree, space="  ")
    SCENE_XML.parent.mkdir(parents=True, exist_ok=True)
    out_tree.write(str(SCENE_XML), encoding="unicode", xml_declaration=False)
    print(f"Scene written → {SCENE_XML}")


if __name__ == "__main__":
    generate_scene()
