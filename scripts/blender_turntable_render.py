#!/usr/bin/env python3
"""
Run INSIDE Blender: headless turntable PNG sequence → output directory.

EEVE/OpenGL fails on servers without DISPLAY; this script uses **Cycles CPU**
so `--background` works without X11.

Debian Blender also needs NumPy on GLTF import: run with e.g.

  PYTHONPATH=/usr/lib/python3/dist-packages blender --background ...

Usage (from shell):
  PYTHONPATH=/usr/lib/python3/dist-packages \\
  blender --background --python blender_turntable_render.py -- \\
    glb/path.glb \\
    output_prefix_dir \\
  blender --python blender_turntable_render.py -- \\
    model.glb /tmp/png_out 150 1920 1080 [cycles_samples optional, default 40]

Outputs ``turntable_0001.png`` … ``turntable_NNNN.png``.
"""
# This script is executed by Blender's bundled Python; do not import bpy at top in normal python.

import math
import os
import sys

try:
    import bpy
    from mathutils import Vector
except ImportError:
    print("Run this script with: blender --background --python ...", file=sys.stderr)
    sys.exit(1)


def _argv_after_dd() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]




def _world_corners(obj) -> list:
    pts = []
    for c in getattr(obj, "bound_box", ()):
        pts.append(obj.matrix_world @ Vector(c))
    return pts


def _scene_bounds(mesh_objects: list) -> tuple:
    amin = Vector((1e30, 1e30, 1e30))
    amax = Vector((-1e30, -1e30, -1e30))
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        try:
            for p in _world_corners(obj):
                amin.x, amin.y, amin.z = min(amin.x, p.x), min(amin.y, p.y), min(amin.z, p.z)
                amax.x, amax.y, amax.z = max(amax.x, p.x), max(amax.y, p.y), max(amax.z, p.z)
        except ReferenceError:
            continue
    if amin.x > amax.x:
        return Vector((0, 0, 0)), 1.0
    diag = (amax - amin).length
    centre = (amin + amax) * 0.5
    return centre, max(diag, 1e-4)


def main() -> None:
    args = _argv_after_dd()
    if len(args) < 3:
        print(
            "Usage: blender --background --python blender_turntable_render.py -- \\",
            "<model.glb> <out_png_dir/> <frame_count>",
            file=sys.stderr,
        )
        sys.exit(2)

    glb_path = os.path.abspath(args[0])
    out_dir = os.path.abspath(args[1])
    num_frames = max(8, int(args[2]))
    res_x = int(args[3]) if len(args) > 3 else 1920
    res_y = int(args[4]) if len(args) > 4 else 1080
    num_samples = int(args[5]) if len(args) > 5 else 40

    if not os.path.isfile(glb_path):
        print(f"GLB not found: {glb_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)

    # Fresh scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    after = set(bpy.data.objects) - before
    roots = [o for o in after if o.parent is None]
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    # If everything is parented below an armature, roots may still be OK; otherwise
    # parent bare meshes to pivot when no hierarchy roots were added.
    if not roots:
        roots = mesh_objs[:] or list(after)


    # Remove default objects if any
    for o in list(bpy.context.scene.objects):
        if o.type == "LIGHT" and o.name == "Light":
            bpy.data.objects.remove(o, do_unlink=True)
        if o.type == "CAMERA" and o.name == "Camera":
            bpy.data.objects.remove(o, do_unlink=True)

    centre, diag = _scene_bounds(mesh_objs)

    # Move root objects so model centre is at origin
    for r in roots:
        r.matrix_world.translation -= centre

    # Pivot for rotation
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
    pivot = bpy.context.active_object
    pivot.name = "TurntablePivot"
    for r in roots:
        r.parent = pivot
        r.matrix_parent_inverse = pivot.matrix_world.inverted()

    # Camera + light
    cam_data = bpy.data.cameras.new("TurntableCam")
    cam_obj = bpy.data.objects.new("TurntableCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    radius = diag * 2.2
    cam_obj.location = (radius, -radius * 0.45, diag * 0.55)
    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = pivot
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    sun = bpy.data.lights.new("KeySun", type="SUN")
    sun.energy = 2.5
    sun_obj = bpy.data.objects.new("KeySun", sun)
    bpy.context.scene.collection.objects.link(sun_obj)
    sun_obj.location = (3, -2, 6)
    sun_obj.rotation_euler = (math.radians(45), 0, math.radians(30))

    fill = bpy.data.lights.new("Fill", type="AREA")
    fill.energy = 250
    fill.size = 5
    fill_obj = bpy.data.objects.new("Fill", fill)
    bpy.context.scene.collection.objects.link(fill_obj)
    fill_obj.location = (-radius, radius * 0.3, diag * 0.8)

    scene = bpy.context.scene
    # Cycles CPU: no GLX/EGL display required (unlike EEVEE).
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(8, num_samples)
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = num_frames
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_file_extension = True

    # World background (match project page dark)
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.06, 0.09, 0.15, 1.0)
        bg.inputs[1].default_value = 1.0

    # Animate one full rotation
    pivot.rotation_mode = "XYZ"
    pivot.rotation_euler.z = 0
    pivot.keyframe_insert(data_path="rotation_euler", frame=1, index=2)
    pivot.rotation_euler.z = math.tau
    pivot.keyframe_insert(data_path="rotation_euler", frame=num_frames, index=2)
    action = pivot.animation_data and pivot.animation_data.action
    if action:
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    for frame in range(1, num_frames + 1):
        scene.frame_set(frame)
        scene.render.filepath = os.path.join(out_dir, f"turntable_{frame:04d}")
        bpy.ops.render.render(write_still=True)

    print("OK", glb_path, out_dir, num_frames)


if __name__ == "__main__":
    main()
