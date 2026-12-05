"""Procedural tabletop props. All distances are metres; mass is kilograms."""
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

# Bump SCENE_VERSION whenever the props move; episodes store it in
# metadata.scene, and a missing value means version 1 (SCENE_V1 below).
SCENE_VERSION = 2
SCENE_V1 = {"table_top": .505, "cup_start": (.32, -.28, .562), "tray_center": (.43, -.12)}
# Version 2 raises the worktop 9.5 cm and pulls the cup and tray toward the
# right shoulder so a palm-inward right-hand grasp and placement stay >= 3 cm
# inside HumanArmController's clip box and reach cap (see check_reach.py).
TABLE_TOP = .60
# Tray outer half-extents (x, y) and rim wall half-thickness.
TRAY_HALF_EXTENTS = (.10, .075)
TRAY_RIM_THICKNESS = .005
TRAY_FLOOR = .012          # top of the tray's base above the table (where things rest)
TRAY_RIM_TOP = .038        # top of the rim above the table (what a held object must clear)
TRAY_RIM_HALF_HEIGHT = .016
# Cup outer radius and half-height; its free-joint origin is the cup centre.
CUP_RADIUS = .034
CUP_HALF_HEIGHT = .057
CUP_START = np.array([.30, -.27, TABLE_TOP + CUP_HALF_HEIGHT])
TRAY_CENTER = np.array([.30, -.09])
# Cup contacts: MuJoCo uses the larger condim and the larger friction of the
# two geoms, so these apply to every cup contact (fingers, palm, table, tray).
# condim 4 adds torsional friction, so a cup pinched between thumb and fingers
# does not spin about the contact normal; sliding friction stays 1.
CUP_CONDIM = 4
CUP_FRICTION = [1, .005, .001]
# Worktop is 5 cm thick (human_arms.py); legs run from the floor (z = -0.1,
# BASE_SCENE) to the worktop centre, as before.
FLOOR_Z = -.1
LEG_HALF_HEIGHT = (TABLE_TOP - .025 - FLOOR_Z) / 2


def add_workspace(scene):
    """Keep existing worktop; add legs, fixed tray, and a hollow free cup."""
    for x in (.23, 1.01):
        for y in (-.48, .48):
            scene.worldbody.add_geom(name=f"table_leg_{x}_{y}",
                type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x,y,FLOOR_Z+LEG_HALF_HEIGHT],
                size=[.025,.025,LEG_HALF_HEIGHT], rgba=[.22,.24,.27,1])
    tray=scene.worldbody.add_body(name="tray",pos=[*TRAY_CENTER,TABLE_TOP])
    tray.add_geom(name="tray_base",type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0,0,TRAY_FLOOR/2],size=[*TRAY_HALF_EXTENTS,TRAY_FLOOR/2],rgba=[.22,.55,.58,1],
        friction=[1,.01,.001])
    for axis in (0,1):
        for sign in (-1,1):
            pos=[0,0,TRAY_RIM_TOP-TRAY_RIM_HALF_HEIGHT]; size=[*TRAY_HALF_EXTENTS,TRAY_RIM_HALF_HEIGHT]
            pos[axis]=sign*TRAY_HALF_EXTENTS[axis]
            size[axis]=TRAY_RIM_THICKNESS
            tray.add_geom(name=f"tray_rim_{axis}_{sign}",type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,size=size,rgba=[.17,.43,.47,1])
    cup=scene.worldbody.add_body(name="cup",pos=CUP_START)
    cup.add_freejoint(name="cup_free")
    # A real opening: separate convex wall segments, not one solid cylinder.
    cup.add_geom(name="cup_bottom",type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0,0,-(CUP_HALF_HEIGHT-.006)],size=[CUP_RADIUS,.006,0],mass=.06,
        rgba=[.9,.65,.22,1],friction=CUP_FRICTION,condim=CUP_CONDIM)
    segments=24
    for i in range(segments):
        angle=2*np.pi*i/segments
        cup.add_geom(name=f"cup_wall_{i}",type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[.032*np.cos(angle),.032*np.sin(angle),0],
            quat=[np.cos(angle/2),0,0,np.sin(angle/2)],
            size=[.003,.032*np.tan(np.pi/segments)*1.05,.051],
            mass=.12/segments,rgba=[.95,.72,.28,1],friction=CUP_FRICTION,condim=CUP_CONDIM)
    # U-shaped handle, formed from three collision capsules.
    for i,(start,end) in enumerate((([.032,0,.032],[.061,0,.032]),
                                  ([.061,0,.032],[.061,0,-.027]),
                                  ([.061,0,-.027],[.032,0,-.027]))):
        cup.add_geom(name=f"cup_handle_{i}",type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*start,*end],size=[.005,0,0],mass=.01,
            rgba=[.95,.72,.28,1],friction=CUP_FRICTION,condim=CUP_CONDIM)
    # Grasp-assist welds (grasp_assist.py), one per hand, inactive unless
    # --grasp-assist switches one on. Present in every workspace model so
    # nq/nv/nu are the same with or without the assist.
    for side in ("left", "right"):
        palm = f"{side}_{side[0]}h_palm"
        if scene.body(palm) is not None:
            scene.add_equality(name=f"{side}_grasp_assist", type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY, name1=palm, name2="cup", active=False,
                data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])


# Optional free props (view_dual_arms.py --props). They are NOT part of the
# default scene: each adds a free joint, and replay requires the recorded joint
# list to match, so cup_to_tray episodes keep replaying unchanged. Episodes
# store the chosen names in metadata.scene.props and replay rebuilds with them,
# so SCENE_VERSION does not change when a prop is added here.
# Keys: type (box/sphere/cylinder/capsule/mesh), size (MuJoCo half-sizes),
# xy (spawn on the worktop, it rests at TABLE_TOP + half height), mass, rgba.
# The left half of the table is free and inside the left hand's reach
# (HumanArmController clips wrist targets to home +/- 16 cm in x); the worktop's
# front edge is x = 0.16, so keep a prop's footprint behind it.
# Mesh props: put an .obj/.stl in shadow-hand-teleop/assets/ and use
# type "mesh", mesh "<file>", half_height (for the spawn z), optional scale.
# MuJoCo collides with the mesh's convex hull, so hollow shapes fill in.
PROPS_DIR = Path(__file__).resolve().parents[1] / "assets"
PROPS = {
    "block":  {"type": "box", "size": (.025, .025, .025), "xy": (.30, .27), "mass": .05,
               "rgba": (.80, .25, .22, 1)},
    "bottle": {"type": "cylinder", "size": (.03, .08), "xy": (.32, .10), "mass": .15,
               "rgba": (.30, .55, .85, 1)},
    # Round plate whose collision shape is a flat square (collision_box, half
    # sizes) inside the visual rim's corners. Box-on-cylinder contact in MuJoCo
    # gets a single contact point, so a block set down on a thin cylinder sank
    # its corner ~1 cm in and was pushed out hard enough to flip the plate.
    # Box-on-box contact is exact. Success is still the round area
    # (radius - PLATE_MARGIN), which the square fully covers.
    "plate":  {"type": "cylinder", "size": (.07, .006), "xy": (.23, .18), "mass": .40,
               "rgba": (.92, .92, .88, 1), "collision_box": (.062, .062, .006)},
    "apple":  {"type": "sphere", "size": (.035,), "xy": (.24, .04), "mass": .15,
               "rgba": (.75, .15, .15, 1)},
    # Base for block_on_big_block: a 7 cm wooden block, heavy enough not to
    # slide when the small block lands on it.
    "big_block": {"type": "box", "size": (.035, .035, .035), "xy": (.39, .16), "mass": .20,
                  "rgba": (.70, .52, .30, 1)},
    # Real 3D models (object_assets.py, assets/objects/<asset>/): visual mesh
    # plus a convex-decomposition collision model; mass, friction, size and
    # footprint come from the object's object.json. Each "replaces" the
    # primitive prop at the same spot, so the two are never in one scene.
    # The _real tasks below use them. Current meshes are YCB placeholders.
    "real_apple":     {"type": "asset", "asset": "ycb_apple", "xy": (.24, .04), "replaces": "apple"},
    "real_block":     {"type": "asset", "asset": "ycb_block_5cm", "xy": (.30, .27), "replaces": "block"},
    "real_plate":     {"type": "asset", "asset": "ycb_plate_14cm", "xy": (.23, .18), "replaces": "plate"},
    "real_big_block": {"type": "asset", "asset": "ycb_block_7cm", "xy": (.39, .16),
                       "replaces": "big_block"},
    # The team's own objects: SAM 3D meshes of a real apple and banana from
    # photos, sized and weighed by hand (assets/objects/apple, banana).
    "sam_apple": {"type": "asset", "asset": "apple", "xy": (.24, .04), "replaces": "apple"},
    # Lies across the left hand's fingers, beside the plate. Further forward
    # is out of the arm's low reach; this spot overlaps the block's.
    "banana": {"type": "asset", "asset": "banana", "xy": (.36, .30), "clashes": ("block",)},
    # HOL-50: a fixed cabinet with one sliding drawer (open_drawer / close_drawer).
    # Type "articulated": no free joint; see ARTICULATED for its geometry and
    # add_articulated() for the build. xy is the cabinet's centre, in front of
    # the LEFT hand (the right half always holds the cup and tray). Measured
    # with `check_reach.py --drawer`: a palm-down hook on the handle and the
    # whole 12 cm pull stay 4.6 cm inside the clip box and reach cap (x .48 or
    # .55 leave only 2.4 cm; the mirrored spot is the same for the right hand).
    # It overlaps the big block's and banana's default spots, so expand_props
    # refuses those together (footprint check).
    "drawer": {"type": "articulated", "xy": (.52, .25)},
}
# Geometry of articulated props (metres, kilograms). The cabinet is a hollow
# carcass open at the front (-x, toward the operator); the drawer slides out
# along -x on joint "<name>_slide", 0 = closed, `travel` = fully open.
ARTICULATED = {
    "drawer": {
        "cabinet": (.20, .24, .12),       # outer depth x width x height
        "wall": .01,                      # carcass wall thickness
        # A shallow drawer (round 2, block_in_drawer): a palm-down hand holds a
        # block ~10 cm ahead of its wrist with the palm on the block's top, so
        # setting the block on the bottom of a drawer open 12 cm puts the palm
        # over the drawer front. Walls 4 cm and front 5 cm high leave the palm
        # ~1.4 cm clear (7.5 / 9.6 cm stopped it 3 cm short; 4.5 / 5.5 cm
        # still nudged the drawer). A 5 cm block stands 1.6 cm above the walls.
        "box": (.17, .20, .040),          # drawer tray outer depth x width x height
        "front": (.012, .216, .050),      # front panel: inside the carcass opening
        "drawer_wall": .006,
        "clearance": .004,                # drawer bottom above the carcass floor
        "travel": .12,
        "mass": .40,
        "damping": 4.,                    # N s/m: stops it coasting once let go
        "frictionloss": .4,               # N
        # Horizontal bar across the front, standing proud so fingers hook behind it.
        "handle": {"length": .12, "radius": .006, "proud": .03, "height": .055},
        "rgba": {"cabinet": (.45, .33, .22, 1), "front": (.74, .58, .40, 1),
                 "handle": (.62, .64, .67, 1)},
    },
}
# --props shortcuts: "all" keeps meaning the primitive props; "real" is the
# YCB placeholder set; "sam" the team's own SAM 3D objects.
PROP_GROUPS = {"all": [n for n, s in PROPS.items() if s["type"] not in ("asset", "articulated")],
               "real": ["real_apple", "real_block", "real_plate", "real_big_block"],
               "sam": ["sam_apple", "banana"]}


def expand_props(names):
    """--props names with group shortcuts expanded, duplicates removed, conflicts refused."""
    result = []
    for name in names:
        for item in PROP_GROUPS.get(name, [name]):
            if item not in result:
                result.append(item)
    unknown = sorted(set(result) - PROPS.keys())
    if unknown:
        raise ValueError(f"Unknown prop(s) {unknown}; choose from {sorted(PROPS)} or {sorted(PROP_GROUPS)}")
    clashes = [f"{a} and {b}" for i, a in enumerate(result) for b in result[i + 1:]
               if tuple(PROPS[a]["xy"]) == tuple(PROPS[b]["xy"])
               or b in PROPS[a].get("clashes", ()) or a in PROPS[b].get("clashes", ())]
    # An articulated prop (the drawer cabinet) is big: refuse any prop whose
    # footprint overlaps it (scenarios.overlaps also covers the cup and tray).
    if any(is_articulated(name) for name in result):
        import scenarios
        clashes += [f"{a} and {b}" for a, b in scenarios.overlaps(result)
                    if (is_articulated(a) or is_articulated(b)) and a in result and b in result]
    if clashes:
        raise ValueError(f"These props share a spot on the table: {', '.join(clashes)}")
    return result
_PROP_GEOMS = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
               "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
               "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "mesh": mujoco.mjtGeom.mjGEOM_MESH}
# Same contact model as the cup. Rolling friction (condim 6) keeps the apple
# from rolling off the table on its own.
PROP_FRICTION = [1, .005, .001]


def prop_half_height(spec):
    if spec["type"] == "articulated":
        return ARTICULATED[_articulated_name(spec)]["cabinet"][2] / 2
    if spec["type"] == "asset":
        import object_assets
        return object_assets.half_height(spec["asset"])
    if spec["type"] == "mesh":
        return spec["half_height"]
    size = spec["size"]
    return {"box": lambda: size[2], "sphere": lambda: size[0], "cylinder": lambda: size[1],
            "capsule": lambda: size[0] + size[1]}[spec["type"]]()


def _articulated_name(spec):
    return next(name for name, other in PROPS.items() if other is spec)


def is_articulated(name):
    return PROPS.get(name, {}).get("type") == "articulated"


def articulated_joint(name):
    return f"{name}_slide"


def handle_center(name, opening=0.):
    """World centre of an articulated prop's handle bar with the drawer `opening` m out."""
    geometry = ARTICULATED[name]
    depth, _, height = geometry["cabinet"]
    x, y = PROPS[name]["xy"]
    handle = geometry["handle"]
    return np.array([x - depth / 2 - handle["proud"] - opening, y, TABLE_TOP + handle["height"]])


def drawer_origin(name):
    """World position of the drawer body (its tray's centre) when closed."""
    geometry = ARTICULATED[name]
    depth, wall = geometry["cabinet"][0], geometry["wall"]
    tray_depth, _, tray_height = geometry["box"]
    x, y = PROPS[name]["xy"]
    return np.array([x - depth / 2 + geometry["front"][0] + tray_depth / 2, y,
                     TABLE_TOP + wall + geometry["clearance"] + tray_height / 2])


def drawer_front_top(name):
    """World height of the top of a drawer's front panel (its tallest part)."""
    geometry = ARTICULATED[name]
    return drawer_origin(name)[2] - geometry["box"][2] / 2 - .002 + geometry["front"][2]


def handle_offset(name):
    """Handle-bar centre minus the drawer body's position (the same at any opening)."""
    return handle_center(name) - drawer_origin(name)


def add_articulated(scene, name):
    """Fixed cabinet body `<name>_cabinet` plus the sliding drawer body `name`.

    Drawer and cabinet never collide with each other (an exclude pair), so the
    slide is clean; both collide with hands, arms and other objects.
    """
    geometry, spec = ARTICULATED[name], PROPS[name]
    depth, width, height = geometry["cabinet"]
    wall, rgba = geometry["wall"], geometry["rgba"]
    box = mujoco.mjtGeom.mjGEOM_BOX
    cabinet = scene.worldbody.add_body(name=f"{name}_cabinet", pos=[*spec["xy"], TABLE_TOP])
    panels = {   # name: (centre in the cabinet frame, half sizes)
        "floor": ([0, 0, wall / 2], [depth / 2, width / 2, wall / 2]),
        "top": ([0, 0, height - wall / 2], [depth / 2, width / 2, wall / 2]),
        "back": ([depth / 2 - wall / 2, 0, height / 2], [wall / 2, width / 2, height / 2]),
        "left": ([0, width / 2 - wall / 2, height / 2], [depth / 2, wall / 2, height / 2]),
        "right": ([0, -width / 2 + wall / 2, height / 2], [depth / 2, wall / 2, height / 2]),
    }
    for panel, (pos, size) in panels.items():
        cabinet.add_geom(name=f"{name}_cabinet_{panel}", type=box, pos=pos, size=size,
                         rgba=list(rgba["cabinet"]), friction=PROP_FRICTION)
    # Drawer body origin: centre of the drawer tray when closed, its front
    # panel flush with the cabinet front.
    tray_depth, tray_width, tray_height = geometry["box"]
    front_depth, front_width, front_height = geometry["front"]
    thick = geometry["drawer_wall"]
    bottom = wall + geometry["clearance"]
    origin = [-depth / 2 + front_depth + tray_depth / 2, 0, bottom + tray_height / 2]
    drawer = cabinet.add_body(name=name, pos=origin)
    drawer.add_joint(name=articulated_joint(name), type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0],
                     range=[0, geometry["travel"]], limited=True, damping=geometry["damping"],
                     frictionloss=geometry["frictionloss"], armature=.01,
                     solref_limit=[.02, 1], solimp_limit=[.9, .95, .001, .5, 2])
    hx, hy, hz = tray_depth / 2, tray_width / 2, tray_height / 2
    parts = {
        "bottom": ([0, 0, -hz + thick / 2], [hx, hy, thick / 2]),
        "back": ([hx - thick / 2, 0, 0], [thick / 2, hy, hz]),
        "side_left": ([0, hy - thick / 2, 0], [hx, thick / 2, hz]),
        "side_right": ([0, -hy + thick / 2, 0], [hx, thick / 2, hz]),
        "inner_front": ([-hx + thick / 2, 0, 0], [thick / 2, hy, hz]),
    }
    mass = geometry["mass"]
    for part, (pos, size) in parts.items():
        drawer.add_geom(name=f"{name}_{part}", type=box, pos=pos, size=size,
                        rgba=list(rgba["front"]), mass=mass / 8, friction=PROP_FRICTION)
    front_x = -hx - front_depth / 2
    front_z = -hz + front_height / 2 - .002
    drawer.add_geom(name=f"{name}_front", type=box, pos=[front_x, 0, front_z],
                    size=[front_depth / 2, front_width / 2, front_height / 2],
                    rgba=list(rgba["front"]), mass=mass * 3 / 8, friction=PROP_FRICTION)
    handle = geometry["handle"]
    bar_x = -hx - front_depth - handle["proud"]
    bar_z = TABLE_TOP + handle["height"] - (TABLE_TOP + bottom + hz)  # handle height above the table
    half = handle["length"] / 2
    capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    drawer.add_geom(name=f"{name}_handle", type=capsule, fromto=[bar_x, -half, bar_z, bar_x, half, bar_z],
                    size=[handle["radius"], 0, 0], rgba=list(rgba["handle"]), mass=.01,
                    friction=PROP_FRICTION, condim=CUP_CONDIM)
    for i, y in enumerate((-half, half)):
        drawer.add_geom(name=f"{name}_handle_post_{i}", type=capsule,
                        fromto=[bar_x, y, bar_z, -hx - front_depth, y, bar_z], size=[handle["radius"], 0, 0],
                        rgba=list(rgba["handle"]), mass=.005, friction=PROP_FRICTION, condim=CUP_CONDIM)
    scene.add_exclude(bodyname1=f"{name}_cabinet", bodyname2=name)
    # Grasp assist holds the hand to the drawer (its handle), like any held object.
    add_assist_welds(scene, name)


def prop_start(name):
    spec = PROPS[name]
    return np.array([*spec["xy"], TABLE_TOP + prop_half_height(spec)])


def add_assist_welds(scene, name):
    """Inactive grasp-assist welds from each palm to free body `name` (grasp_assist.py)."""
    for side in ("left", "right"):
        palm = f"{side}_{side[0]}h_palm"
        if scene.body(palm) is not None:
            scene.add_equality(name=f"{side}_grasp_assist_{name}", type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY, name1=palm, name2=name, active=False,
                data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])


def add_props(scene, names):
    """Add the named PROPS as free bodies, in PROPS order (stable joint order)."""
    unknown = sorted(set(names) - PROPS.keys())
    if unknown:
        raise ValueError(f"Unknown prop(s) {unknown}; choose from {sorted(PROPS)}")
    expand_props(names)   # refuses props that share a spot
    for name in (n for n in PROPS if n in names):
        spec = PROPS[name]
        if spec["type"] == "articulated":
            add_articulated(scene, name)
            continue
        # Scenario props (scenarios.py) may be turned about +Z ("yaw", degrees).
        half = np.deg2rad(spec.get("yaw", 0.)) / 2
        body = scene.worldbody.add_body(name=name, pos=prop_start(name),
                                        quat=[np.cos(half), 0, 0, np.sin(half)])
        body.add_freejoint(name=f"{name}_free")
        add_assist_welds(scene, name)
        if spec["type"] == "asset":
            import object_assets
            object_assets.add_geoms(scene, body, spec["asset"], name)
            continue
        shape = "box" if "collision_box" in spec else spec["type"]
        geom = body.add_geom(name=f"{name}_geom", type=_PROP_GEOMS[shape],
            rgba=list(spec["rgba"]), mass=spec["mass"], friction=PROP_FRICTION,
            condim=6 if spec["type"] == "sphere" else CUP_CONDIM)
        if "collision_box" in spec:
            geom.size = list(spec["collision_box"])
        elif spec["type"] == "mesh":
            mesh = scene.add_mesh(name=f"{name}_mesh", file=str(PROPS_DIR / spec["mesh"]),
                                  scale=list(spec.get("scale", (1, 1, 1))))
            geom.meshname = mesh.name
        else:
            geom.size = [*spec["size"], *[0] * (3 - len(spec["size"]))]
        # Realistic look on top of the unchanged collision shape (prop_visuals.py).
        from prop_visuals import add_visual
        add_visual(scene, body, name, spec, geom)


# block_in_drawer's block start (centre x, y), from `check_reach.py
# --block-in-drawer`: the left hand's palm-down pick has 4.4 cm to spare, the
# block is 7.4 cm from the open drawer (and its handle) and 5 cm from the
# tray. The window is small: the open hand reaches ~21 cm past its wrist and
# 7 cm toward +y (little finger), which landed on the open drawer from
# x .20 / y .08 on; from y .04 down its thumb lands on the tray's rim instead
# of the block. Placing it in the drawer leaves 2.8 cm (the arm's low reach).
DRAWER_BLOCK_START = (.18, .06)
# Block centre inside the drawer: this far inside its inner walls, and at
# most this far above resting on its bottom (episode_labels).
DRAWER_MARGIN = .01
DRAWER_REST_TOLERANCE = .01

# Scored pick-and-place tasks (view_dual_arms.py --task). object: what to move;
# target: where it must end up, either the fixed "tray" or a free prop
# ("plate"); upright: whether it must also end upright. The props a task
# needs are added automatically. Each task is one-handed: the tray is in the
# right hand's reach, the plate and big block in the left's, not the other way
# round (test_prop_tasks.py checks this). A task with "steps" is a sequence of
# the single tasks it names, done in any order and scored on the final state
# (all must succeed). A task not listed here is still recorded and
# phase-labeled, but its outcome is "not_evaluated". Scenario files
# (scenarios.py, assets/scenarios/) add more entries at import, with a "hand".
TASKS = {
    "cup_to_tray":        {"object": "cup",   "target": "tray",      "upright": True},
    "apple_to_plate":     {"object": "apple", "target": "plate",     "upright": False},
    "block_to_plate":     {"object": "block", "target": "plate",     "upright": False},
    "block_on_big_block": {"object": "block", "target": "big_block", "upright": False},
    # Both on the plate. The plate is small, so apple on the near half and
    # block on the far half; placing the block first tends to get it knocked
    # off by the apple's approach.
    "set_the_table":      {"steps": ["apple_to_plate", "block_to_plate"]},
    # The same tasks with the real 3D models (PROPS real_*); scored the same way.
    "apple_to_plate_real":     {"object": "real_apple", "target": "real_plate", "upright": False},
    "block_to_plate_real":     {"object": "real_block", "target": "real_plate", "upright": False},
    "block_on_big_block_real": {"object": "real_block", "target": "real_big_block", "upright": False},
    "set_the_table_real":      {"steps": ["apple_to_plate_real", "block_to_plate_real"]},
    # The team's SAM 3D objects onto the (YCB) plate.
    "sam_apple_to_plate": {"object": "sam_apple", "target": "real_plate", "upright": False},
    "banana_to_plate":    {"object": "banana", "target": "real_plate", "upright": False},
    # HOL-50 open/close tasks on an articulated prop (no object to carry, no
    # target): "articulation" names the prop, its joint, the joint value the
    # episode starts from (setup(task=...) and H reset to it) and the goal.
    # Scored by episode_labels.articulated_outcome. Not randomized.
    "open_drawer":  {"articulation": {"prop": "drawer", "joint": "drawer_slide", "start": 0.0,
                                      "goal": "open", "open_fraction": 0.7}, "hand": "left"},
    "close_drawer": {"articulation": {"prop": "drawer", "joint": "drawer_slide", "start": 0.12,
                                      "goal": "closed", "closed_tolerance": 0.01}, "hand": "left"},
    # Round 2: put the block in the drawer. "starts" moves a prop's start spot
    # for this task only (task_layout); the block's default spot (.30, .27) is
    # where the drawer front ends up when open. DRAWER_BLOCK_START is measured
    # with `check_reach.py --block-in-drawer`. "joint_starts" sets an
    # articulated joint's start for a task that is not itself an open/close
    # task: block_to_drawer alone starts with the drawer fully open.
    "block_to_drawer": {"object": "block", "target": "drawer", "upright": False, "hand": "left",
                        "starts": {"block": DRAWER_BLOCK_START}, "joint_starts": {"drawer_slide": 0.12}},
    # Ordered: each step starts after the previous one is done (episode_labels.label_steps).
    "block_in_drawer": {"steps": ["open_drawer", "block_to_drawer", "close_drawer"], "ordered": True,
                        "hand": "left", "starts": {"block": DRAWER_BLOCK_START}},
}
# An object counts as on the plate when its centre is this far inside the rim,
# and on a block when its centre is this far inside the block's top face.
PLATE_MARGIN = .01
STACK_MARGIN = .01


def task_spec(task):
    """Single-step TASKS entry, or the cup_to_tray spec for an unknown task (old default)."""
    spec = TASKS.get(task, TASKS["cup_to_tray"])
    if "steps" in spec:
        raise ValueError(f"{task} has steps; use task_steps() and a step's spec")
    return spec


def task_steps(task):
    """Single-step task names making up `task` ([task] itself if it has no steps)."""
    return list(TASKS.get(task, {}).get("steps", [task]))


def task_articulation(task):
    """The task's articulation spec (see TASKS open_drawer), or None for pick-and-place."""
    return (TASKS.get(task) or {}).get("articulation")


def task_object(spec):
    """What a single-step task's hand acts on: its object, or its articulated prop."""
    return spec.get("object") or (spec.get("articulation") or {}).get("prop")


def articulation_range(articulation):
    """(low, high) joint range of an articulation spec's prop."""
    return 0., ARTICULATED[articulation["prop"]]["travel"]


def task_joint_starts(model, task):
    """{qpos address: value} that put the task's articulated joint at its start.

    HumanArmController.reset applies these after mj_resetData (setup(task=...)
    stores them), so a model starts, and every H/reset returns, there. The
    model's qpos0 stays 0: MuJoCo places a slide joint's body at
    (qpos - qpos0) along its axis, so 0 is always "closed". Empty for tasks
    without an articulation.
    """
    articulation = task_scene_articulation(task)
    if articulation is None:
        return {}
    low, high = articulation_range(articulation)
    if not low <= articulation["start"] <= high:
        raise ValueError(f"{task}: start {articulation['start']} is outside {articulation['joint']}'s range")
    return {int(model.joint(articulation["joint"]).qposadr[0]): float(articulation["start"])}


def task_scene_articulation(task):
    """The articulated joint a task's scene has, with its start: {"prop", "joint", "start", ...}.

    An open/close task's own articulation (unchanged). Otherwise the first
    step that sets one, in order: its articulation, or its "joint_starts"
    (block_in_drawer: open_drawer's, so the drawer starts closed;
    block_to_drawer alone: fully open). None if the task has no such joint.
    """
    own = task_articulation(task)
    if own is not None:
        return own
    for step in task_steps(task):
        spec = TASKS.get(step) or {}
        if spec.get("articulation"):
            return spec["articulation"]
        for joint, start in spec.get("joint_starts", {}).items():
            prop = next(name for name in ARTICULATED if articulated_joint(name) == joint)
            return {"prop": prop, "joint": joint, "start": float(start)}
    return None


def task_starts(task):
    """{prop: (x, y)} start spots a task moves (its own "starts", then its steps')."""
    starts = {}
    for name in (task, *task_steps(task)):
        for prop, xy in (TASKS.get(name) or {}).get("starts", {}).items():
            starts.setdefault(prop, tuple(xy))
    return starts


def apply_task_layout(task):
    """Move the task's props to their task start spots in PROPS; return what to restore.

    Same mechanism as randomize.place: the scene build, the at-start check
    (object_start) and H all read PROPS. The live viewer applies it for the
    whole run; scripts and tests use task_layout() so it is undone.
    """
    saved = {}
    for prop, xy in task_starts(task).items():
        saved[prop] = PROPS[prop]["xy"]
        PROPS[prop]["xy"] = tuple(xy)
    return saved


def restore_layout(saved):
    for prop, xy in saved.items():
        PROPS[prop]["xy"] = xy


@contextmanager
def task_layout(task):
    """apply_task_layout() for the duration of a with block."""
    saved = apply_task_layout(task)
    try:
        yield
    finally:
        restore_layout(saved)


def drawer_interior(name):
    """(centre, half_extents) of a drawer's inside, in the drawer body's frame.

    The centre is on the bottom's top face; the half extents are to the inner
    faces of the walls (x, y) and the walls' height above the bottom (z).
    """
    geometry = ARTICULATED[name]
    hx, hy, hz = (v / 2 for v in geometry["box"])
    thick = geometry["drawer_wall"]
    return np.array([0., 0., -hz + thick]), np.array([hx - thick, hy - thick, 2 * hz - thick])


def task_objects(task):
    """Objects and targets a task involves, in order, without duplicates."""
    names = []
    for step in task_steps(task):
        spec = TASKS.get(step, {})
        for name in (task_object(spec), spec.get("target")):
            if name and name not in names:
                names.append(name)
    return names


def task_props(task):
    """Props (PROPS names) a task needs in the scene, plus a scenario's unscored extras."""
    names = [name for name in task_objects(task) if name in PROPS]
    return names + [name for name in TASKS.get(task, {}).get("extras", []) if name not in names]


def object_start(name):
    return CUP_START.copy() if name == "cup" else prop_start(name)


def task_held_objects(task):
    """Objects a task's hand picks up (the cup for an unknown task)."""
    if task not in TASKS:
        return ["cup"]
    names = []
    for step in task_steps(task):
        name = task_object(TASKS[step])
        if name not in names:
            names.append(name)
    return names


def object_half_height(name):
    return CUP_HALF_HEIGHT if name == "cup" else prop_half_height(PROPS[name])


def prop_footprint(name):
    """("round", radius) or ("box", (half_x, half_y)): a target's top, for scoring."""
    spec = PROPS[name]
    if spec["type"] == "articulated":   # the cabinet's outline
        depth, width, _ = ARTICULATED[name]["cabinet"]
        return "box", (depth / 2, width / 2)
    if spec["type"] == "asset":
        import object_assets
        return object_assets.footprint(spec["asset"])
    if spec["type"] == "box":
        return "box", tuple(spec["size"][:2])
    return "round", float(spec["size"][0])


# Scenario files (assets/scenarios/*.json) add their props and tasks here.
# scenarios.py imports this module lazily, so the cycle is safe.
import scenarios as _scenarios  # noqa: E402
_scenarios.register()
