"""Witness Solver: evaluated observations -> world rays -> 3D motion."""
import bpy
import gpu
from math import cos, sin, tau
from typing import NamedTuple
from functools import lru_cache
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_location_3d
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from mathutils import Matrix, Quaternion, Vector
from . import depth
from .solver import intersect_rays, interpolate_depth, prepare_depth_curve
from .rigid import fit_pose, prepare_motion

bl_info = {
    "name": "Witness Solver", "author": "Witness Solver contributors",
    "version": (1, 0, 0), "blender": (4, 2, 4),
    "location": "3D View / Movie Clip Editor > Sidebar > Witness",
    "description": "Multi-View Point & Rigid Body Tracking",
    "category": "Tracking",
}

HAS_ACTION_SLOTS = 'action_slot' in bpy.types.AnimData.bl_rna.properties

_busy = False
_status = {}
_preview = {}
_preview_frames = {}
_depth_curves = {}
_rigid_preview = {}
_rigid_motion = {}
_range_subscription = object()
_timeline_handler = None
_viewport_handler = None
_marker_handler = None
ACTIVE_POINT_SCALE = 1.2
ACTIVE_POINT_LINE_WIDTH = 1.75
MARKER_CIRCLE = tuple((cos(tau*i/24), sin(tau*i/24)) for i in range(24))
VIEW_COLORS = ((.26, .70, 1), (.98, .38, .67), (.65, .81, .32),
               (.68, .54, 1), (.20, .84, .75), (1, .60, .31))
QUALITY_COLORS = (
    (0.80, 0.20, 0.18, 1),  # No views
    (0.95, 0.65, 0.16, 1),  # Estimated depth
    (0.28, 0.57, 0.98, 1),  # Two views
    (0.24, 0.75, 0.38, 1),  # Three or more views
    (0.59, 0.36, 0.75, 1),  # Observations present, no solution
)


RIGID_QUALITY_COLORS = (
    QUALITY_COLORS[0],  # No pose
    (0.20, 0.72, 0.78, 1),  # Position only
    QUALITY_COLORS[2],  # Axis pose
    QUALITY_COLORS[3],  # Full pose
    QUALITY_COLORS[4],  # Filled gap
    QUALITY_COLORS[1],  # Estimated points
)


class RigidMotion(NamedTuple):
    poses: dict
    quality_runs: tuple


class PointResidual(NamedTuple):
    predicted: Vector
    reconstructed: Vector
    distance: float
    estimated: bool


class RigidPreview(NamedTuple):
    frame: float
    pose: tuple | None
    drive_error: str | None
    residuals: dict


RIGID_POINT_COLUMN = 0.48
RIGID_WEIGHT_COLUMN = 0.51


def schedule_sync(self=None, context=None):
    scene = context.scene if context else bpy.context.scene
    if _busy or not scene or not scene.mvt.auto_update:
        return
    if not bpy.app.timers.is_registered(refresh_settings):
        bpy.app.timers.register(refresh_settings, first_interval=0.05)


def update_point_input(self, context):
    if _busy:
        return
    point = self
    if isinstance(self, MVT_Observation):
        _depth_curves.pop(self.as_pointer(), None)
        point = self.id_data.path_resolve(self.path_from_id().rsplit('.observations[', 1)[0])
    _preview_frames.pop(point.as_pointer(), None)
    _status.pop(point.as_pointer(), None)
    scene = self.id_data
    _rigid_preview.pop(scene.as_pointer(), None)
    _rigid_motion.pop(scene.as_pointer(), None)
    redraw_editors()
    schedule_sync(self, context)


def update_output_empty(point, context):
    point['drive_output'] = point.output is not None
    update_point_input(point, context)


def update_rigid_settings(self, context):
    if not _busy:
        scene = self.id_data
        key = scene.as_pointer()
        if isinstance(self, MVT_Point):
            _rigid_preview.pop(key, None)
            _rigid_motion.pop(key, None)
        else:
            body = (self if isinstance(self, MVT_RigidBody)
                    else scene.path_resolve(self.path_from_id().rsplit('.members[', 1)[0]))
            _rigid_preview.get(key, {}).pop(body.as_pointer(), None)
            _rigid_motion.get(key, {}).pop(body.as_pointer(), None)
        schedule_sync(self, context)
        redraw_editors()


def update_rigid_target(self, context):
    previous = self.rigid_reference_target
    if previous and previous != self.rigid_target and not any(
            body != self and body.rigid_target == previous for body in self.id_data.mvt.rigid_bodies):
        remove_rigid_binding(previous, rigid_binding(previous))
    self['rigid_drive_output'] = False
    clear_rigid_drive_base(self)
    update_rigid_settings(self, context)


def clear_rigid_drive_base(settings):
    settings.rigid_drive_base_target = None
    settings.rigid_drive_held = False


def read_rigid_rotation(obj):
    if obj.rotation_mode == 'QUATERNION':
        return obj.rotation_quaternion.copy()
    if obj.rotation_mode == 'AXIS_ANGLE':
        angle, x, y, z = obj.rotation_axis_angle
        return Quaternion((x, y, z), angle)
    return obj.rotation_euler.to_quaternion()


def is_held_rigid_pose(settings, target):
    if not settings.rigid_drive_held or settings.rigid_drive_base_target != target:
        return False
    saved = Quaternion(settings.rigid_drive_held_rotation)
    current = read_rigid_rotation(target)
    if current.dot(saved) < 0:
        saved.negate()
    return ((target.location - Vector(settings.rigid_drive_held_location)).length_squared <= 1e-12
            and (Vector(current) - Vector(saved)).length_squared <= 1e-12)


def update_rigid_drive(self, context):
    if not _busy:
        _rigid_preview.pop(self.id_data.as_pointer(), None)
        schedule_sync(self, context)
        redraw_editors()


def update_mode(self, context):
    schedule_sync(self, context)
    redraw_editors()


def update_auto(self, context):
    configure_frame_handler()
    schedule_sync(self, context)
    redraw_editors()


def update_overlays(self, context):
    if self.show_overlays:
        schedule_sync(self, context)
    redraw_editors()


def sync_preview_range(scene):
    if not scene.mvt.use_custom_range or not scene.use_preview_range:
        return
    start, end = bake_range(scene)
    scene.frame_preview_end = max(scene.frame_preview_end, end)
    scene.frame_preview_start = start
    scene.frame_preview_end = end


def update_range(self, context):
    sync_preview_range(self.id_data)
    _rigid_motion.pop(self.id_data.as_pointer(), None)
    schedule_sync(self, context)


def update_custom_range(self, context):
    if not self.use_custom_range:
        self.id_data.use_preview_range = False
    update_range(self, context)


def preview_range_toggled():
    scene = bpy.context.scene
    if scene:
        sync_preview_range(scene)


def subscribe_preview_range():
    bpy.msgbus.clear_by_owner(_range_subscription)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Scene, "use_preview_range"),
                            owner=_range_subscription, args=(), notify=preview_range_toggled)


def redraw_editors(self=None, context=None):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {'DOPESHEET_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


def camera_poll(self, obj):
    return obj.type == 'CAMERA'


def empty_poll(self, obj):
    return obj.type == 'EMPTY' and not obj.get('mvt_role')


def output_poll(self, obj):
    return obj.type == 'EMPTY' and obj.is_editable and obj.get('mvt_role') != 'helper'


class MVT_DepthSample(bpy.types.PropertyGroup):
    frame: IntProperty()
    depth: FloatProperty()


class MVT_QualityRun(bpy.types.PropertyGroup):
    start: IntProperty()
    end: IntProperty()
    quality: IntProperty()


def view_color_get(obs):
    index = int(obs.path_from_id().rsplit('[', 1)[1][:-1])
    return observation_color(obs, index)


def view_color_set(obs, color):
    obs['_view_color'] = tuple(color)


def editable_observation_track(obs):
    if obs.mode != 'TRACK' or not obs.clip or not obs.clip.is_editable:
        return None
    track = observation_track(obs)
    if track and not (track.is_property_readonly('color') or track.is_property_readonly('use_custom_color')):
        return track
    return None


def apply_view_color(obs, context):
    if obs.write_track_color:
        track = editable_observation_track(obs)
        if track:
            track.color = tuple(obs.view_color)
            track.use_custom_color = True
    redraw_editors(obs, context)


def update_observation_track(obs, context):
    # The write opt-in belongs to the previous track binding.
    if obs.write_track_color:
        obs['write_track_color'] = False
    update_point_input(obs, context)


class MVT_Observation(bpy.types.PropertyGroup):
    name: StringProperty(default="View")
    expanded: BoolProperty(default=True)
    view_color: FloatVectorProperty(name="View Color", subtype='COLOR_GAMMA', size=3, min=0, max=1,
                                    get=view_color_get, set=view_color_set, update=apply_view_color,
                                    description="Color of this view's ray. Starts from the clip track color or this view's default")
    write_track_color: BoolProperty(name="Set Track Color", default=False, update=apply_view_color,
                                    description="Write the swatch to this track in the Clip Editor. Off leaves the current clip color in place")
    undistort: BoolProperty(name="Undistort", default=True, update=update_point_input,
                            description="Use Blender's clip lens calibration to undistort the tracked position")
    enabled: BoolProperty(name="Enabled", default=True, update=update_point_input)
    weight: FloatProperty(name="Weight", default=1, min=0, max=1000, update=update_point_input)
    mode: EnumProperty(name="Input", items=[('TRACK', "Tracker", "Use an exact, enabled tracking marker"),
                                             ('EMPTY', "Empty", "Ray from camera through evaluated Empty")], update=update_observation_track)
    camera: PointerProperty(name="Camera", type=bpy.types.Object, poll=camera_poll, update=update_point_input)
    clip: PointerProperty(name="Clip", type=bpy.types.MovieClip, update=update_observation_track)
    tracking_object: StringProperty(name="Tracking Object", default="Camera", update=update_observation_track)
    track: StringProperty(name="Track", update=update_observation_track)
    source: PointerProperty(name="Empty", type=bpy.types.Object, poll=empty_poll, update=update_point_input)
    helper: PointerProperty(type=bpy.types.Object)
    depth_samples: CollectionProperty(type=MVT_DepthSample)
    reference_camera: PointerProperty(type=bpy.types.Object)


def point_group_suggestions(self, context, edit_text):
    groups = {}
    for point in self.id_data.mvt.points:
        group = point.point_group.strip()
        if group:
            groups.setdefault(group.casefold(), group)
    return [groups[key] for key in sorted(groups)]


class MVT_Point(bpy.types.PropertyGroup):
    name: StringProperty(default="Point")
    point_group: StringProperty(name="Group", search=point_group_suggestions, update=update_rigid_settings,
                                description="Type a group name or choose an existing Point group")
    visible: BoolProperty(name="Show in Viewport", default=True, update=redraw_editors)
    marker_color: FloatVectorProperty(name="Point Color", subtype='COLOR_GAMMA', size=3, min=0, max=1,
                                      default=(0.24, 0.75, 0.38), update=redraw_editors,
                                      description="Color of this preview point")
    drive_output: BoolProperty(name="Drive Output Empty", default=True, update=update_point_input,
                               description="Move the assigned Empty while previewing; disable to preview without changing the Empty")
    observations: CollectionProperty(type=MVT_Observation)
    active_observation: IntProperty()
    output: PointerProperty(name="Output Empty", type=bpy.types.Object, poll=output_poll,
                            update=update_output_empty)
    main_camera: PointerProperty(name="Main Camera", type=bpy.types.Object, poll=camera_poll,
                                 description=("Optional. Leave empty to fit all valid views by weight. Select a camera to lock "
                                              "its observed screen position and solve depth from other views"),
                                 update=update_point_input)
    quality_runs: CollectionProperty(type=MVT_QualityRun)
    missing_mode: EnumProperty(name="Single View", items=[
        ('RAY_DEPTH', 'Automatic Depth', 'Follow the surviving ray with depth interpolated from surrounding multi-view frames'),
        ('HOLD', 'Hold World Position', 'Keep last position when fewer than two views remain')],
        default='RAY_DEPTH', update=update_point_input)
    min_angle: FloatProperty(name="Minimum Angle (degrees)", default=1, min=0.01, max=90, update=update_point_input)
    max_error: FloatProperty(name="Maximum Ray RMS", description="World units; zero disables this limit",
                             default=0, min=0, update=update_point_input)


class MVT_RigidMember(bpy.types.PropertyGroup):
    rigid_use: BoolProperty(name="Use for Rigid Body", default=True, update=update_rigid_settings)
    group_use: EnumProperty(items=[
        ('AUTO', 'Use Group', 'Use the point when it belongs to the selected group'),
        ('INCLUDE', 'Include', 'Use this point with the selected group'),
        ('EXCLUDE', 'Exclude', 'Skip this point while using a group'),
    ], default='AUTO', update=update_rigid_settings)
    rigid_weight: FloatProperty(name="Point Weight", default=1, min=0, max=1, precision=2,
                                description="Influence of this point on the rigid pose. Zero excludes the point",
                                update=update_rigid_settings)
    rigid_reference: FloatVectorProperty(size=3)
    rigid_has_reference: BoolProperty(default=False)


def rigid_output_poll(body, obj):
    return all(other == body or other.rigid_target != obj for other in body.id_data.mvt.rigid_bodies)


class MVT_RigidBody(bpy.types.PropertyGroup):
    name: StringProperty(name="Rigid Body", default="Rigid Body")
    point_group: StringProperty(name="Point Group", search=point_group_suggestions, update=update_rigid_settings,
                                description="Start with points in this group. Use the eye icons to include or exclude individual points")
    group_points_only: BoolProperty(name="Show Group Points", default=False, update=redraw_editors,
                                    description="Show the selected group and individually included points in the list")
    members: CollectionProperty(type=MVT_RigidMember)
    rigid_target: PointerProperty(name="Output Object", type=bpy.types.Object, poll=rigid_output_poll, update=update_rigid_target)
    rigid_drive_output: BoolProperty(name="Drive Output Object", default=False, update=update_rigid_drive,
                                      description="Follow the rigid motion while keeping the output transform editable. Turning off stops live driving")
    rigid_drive_base_target: PointerProperty(type=bpy.types.Object)
    rigid_drive_base_location: FloatVectorProperty(size=3)
    rigid_drive_base_rotation: FloatVectorProperty(size=4, subtype='QUATERNION', default=(1, 0, 0, 0))
    rigid_drive_held: BoolProperty(default=False)
    rigid_drive_held_location: FloatVectorProperty(size=3)
    rigid_drive_held_rotation: FloatVectorProperty(size=4, subtype='QUATERNION', default=(1, 0, 0, 0))
    rigid_reference_target: PointerProperty(type=bpy.types.Object)
    rigid_reference_location: FloatVectorProperty(size=3, subtype='TRANSLATION')
    rigid_reference_has_location: BoolProperty(default=False)
    rigid_reference_driver_location: FloatVectorProperty(size=3, subtype='TRANSLATION')
    rigid_reference_driver_rotation: FloatVectorProperty(size=4, subtype='QUATERNION', default=(1, 0, 0, 0))
    rigid_captured_frame: IntProperty()
    rigid_captured_subframe: FloatProperty()
    rigid_rotation: FloatVectorProperty(size=4, subtype='QUATERNION', default=(1, 0, 0, 0))
    rigid_axis_size: FloatProperty(default=1)
    rigid_estimate_weight: FloatProperty(name="Estimated Point Weight", default=0, min=0, max=1,
                                         update=update_rigid_settings,
                                         description="Weight multiplier for points with depth estimated from one camera when fitting the rigid pose. Zero excludes those points")
    rigid_stabilize: BoolProperty(name="Estimate Missing Rotation", default=True, update=update_rigid_settings,
                                  description="Use nearby measured poses to estimate the rotation that the current points cannot determine")
    rigid_fill_gaps: BoolProperty(name="Fill Missing Poses", default=False, update=update_rigid_settings,
                                  description="Interpolate position and rotation over gaps bounded by usable poses")


class MVT_Settings(bpy.types.PropertyGroup):
    mode: EnumProperty(name="Mode", items=[
        ('POINT', 'Point', 'Set up observations and reconstruct individual 3D points'),
        ('RIGID', 'Rigid Body', 'Fit object position and rotation from reconstructed points'),
    ], default='POINT', update=update_mode)
    rigid_bodies: CollectionProperty(type=MVT_RigidBody)
    active_rigid_body: IntProperty(update=redraw_editors)
    rigid_bodies_migrated: BoolProperty(default=False, options={'HIDDEN'})
    points: CollectionProperty(type=MVT_Point)
    active_point: IntProperty(update=redraw_editors)
    auto_update: BoolProperty(name="Live Updates", default=False, update=update_auto,
                              description="Update on frame changes and Witness Solver settings edits. Use Update after editing scene inputs")
    use_custom_range: BoolProperty(name="Custom Range", default=False, update=update_custom_range)
    frame_start: IntProperty(name="Start", default=1, update=update_range)
    frame_end: IntProperty(name="End", default=250, update=update_range)
    show_overlays: BoolProperty(name="Show Witness Solver Overlays", default=True, update=update_overlays)
    show_quality: BoolProperty(name="Timeline Quality", default=True, update=redraw_editors,
                               description="Green: 3+ views; blue: 2; amber: single-view depth; red: missing; purple: no solution")
    show_rigid_quality: BoolProperty(
        name="Solve Quality", default=False, update=redraw_editors,
        description=("Show rigid pose quality on the Timeline and point residual lines in 3D. "
                     "Green: full pose; blue: axis; cyan: position only; amber: estimated; purple: filled; red: no pose"))
    show_point_markers: BoolProperty(name="Solved Points", default=True, update=redraw_editors,
                                      description="Show the reconstructed point markers in Point mode")
    show_rigid_axes: BoolProperty(name="Pose Axes", default=True, update=redraw_editors,
                                  description="Show the RGB coordinate axes of the solved rigid pose")
    rigid_axis_scale: FloatProperty(name="Pose Axis Scale", default=1.0, min=0.05, max=20.0,
                                    update=redraw_editors,
                                    description="Scale the pose axes relative to the captured reference size")
    rigid_axis_width: FloatProperty(name="Pose Axis Width", default=1.0, min=0.5, max=8,
                                    update=redraw_editors, description="Pose axis thickness in screen pixels")
    show_rigid_points: BoolProperty(name="Solved Points", default=True, update=redraw_editors,
                                    description="Show the reconstructed points for Rigid Body")
    marker_shape: EnumProperty(name="Point Style", items=[
        ('DOT', 'Dot', 'Filled circle', 0),
        ('CROSS', 'Cross', 'Crosshair', 1),
        ('RING', 'Ring', 'Open circle', 2),
        ('SQUARE', 'Square Dot', 'Filled square', 3),
        ('EMPTY', 'Match Empty', 'Use the assigned Empty display shape and size; use a square when no outline is available', 4),
        ('SPHERE', 'Sphere', 'Three wire circles like a Sphere Empty, sized in screen pixels', 5),
        ('CUBE', 'Cube', 'Wire cube like a Cube Empty, sized in screen pixels', 6),
    ], default='DOT', update=redraw_editors)
    marker_size: IntProperty(name="Point Size (px)", default=16, min=3, max=60, update=redraw_editors,
                             description="Screen-space marker size for all points in this scene")
    tracker_overlay: BoolProperty(name="View Rays", default=False, update=redraw_editors,
                                  description="Draw rays from valid Tracker and Empty observations")
    ray_style: EnumProperty(name="Ray Style", items=[
        ('DASHED', 'Dashed', 'Draw observation rays with a fixed screen-space dash length'),
        ('SOLID', 'Solid', 'Draw uninterrupted observation rays'),
    ], default='DASHED', update=redraw_editors)
    ray_width: FloatProperty(name="Line Width", default=1.5, min=.5, max=8, update=redraw_editors,
                             description="Observation ray thickness in screen pixels")
    ray_opacity: FloatProperty(name="Line Opacity", default=.75, min=0, max=1, subtype='FACTOR',
                               update=redraw_editors, description="Opacity of observation rays")
    show_advanced: BoolProperty(name="Options", default=False)


def bake_range(scene):
    settings = scene.mvt
    if settings.use_custom_range:
        return tuple(sorted((settings.frame_start, settings.frame_end)))
    return scene.frame_start, scene.frame_end


def current_point(scene):
    settings = scene.mvt
    return settings.points[settings.active_point] if 0 <= settings.active_point < len(settings.points) else None


def current_rigid_body(scene):
    settings = scene.mvt
    index = settings.active_rigid_body
    return settings.rigid_bodies[index] if 0 <= index < len(settings.rigid_bodies) else None


def rigid_reference_valid(body):
    return body is not None and body.rigid_target is not None and body.rigid_target == body.rigid_reference_target


def point_in_group(point, group):
    return point.point_group.strip().casefold() == group.strip().casefold()


def rigid_uses_point(body, point, member):
    if not body.point_group.strip():
        return member.rigid_use
    if member.group_use == 'AUTO':
        return point_in_group(point, body.point_group)
    return member.group_use == 'INCLUDE'


def rigid_members(body):
    return [(point, member) for point, member in zip(body.id_data.mvt.points, body.members)
            if rigid_uses_point(body, point, member) and member.rigid_weight > 0 and member.rigid_has_reference]


def rigid_samples(body, results, members):
    samples = []
    for point, member in members:
        result = results.get(point.as_pointer())
        if result:
            estimated = result[3] == 1
            weight = member.rigid_weight * (body.rigid_estimate_weight if estimated else 1.0)
            if weight > 0:
                samples.append((member.rigid_reference, result[0], weight, estimated))
    return samples


def solve_rigid_frame(scene, depsgraph, results=None, body=None, members=None):
    body = body if body is not None else current_rigid_body(scene)
    if not rigid_reference_valid(body):
        return None
    if members is None:
        members = rigid_members(body)
    if results is None:
        results = {point.as_pointer(): solve_point(scene, point, depsgraph, scan=[]) for point, _ in members}
    samples = rigid_samples(body, results, members)
    motion = _rigid_motion.get(scene.as_pointer(), {}).get(body.as_pointer())
    prepared = motion.poses.get(scene.frame_current) if motion else None
    rotation = Quaternion(body.rigid_rotation)
    if samples:
        if prepared and prepared[2] in (1, 2):
            rotation = prepared[1]
        return fit_pose(samples, rotation)
    return prepared if prepared and prepared[2] == 4 else None


def current_rigid_preview(scene, body=None):
    body = body if body is not None else current_rigid_body(scene)
    if body is None:
        return None
    preview = _rigid_preview.get(scene.as_pointer(), {}).get(body.as_pointer())
    return preview if preview and preview.frame == scene.frame_current_final else None


def rigid_point_residuals(body, pose, results):
    if not pose:
        return {}
    pivot, rotation = pose[:2]
    residuals = {}
    for point, member in zip(body.id_data.mvt.points, body.members):
        key = point.as_pointer()
        result = results.get(key)
        if rigid_uses_point(body, point, member) and member.rigid_has_reference and result:
            predicted = pivot + rotation @ Vector(member.rigid_reference)
            reconstructed = result[0]
            residuals[key] = PointResidual(predicted, reconstructed,
                                           (reconstructed - predicted).length, result[3] == 1)
    return residuals


def draw_timeline_quality():
    context = bpy.context
    scene, region = context.scene, context.region
    if (not scene or not scene.mvt.show_overlays or not region or region.height < 8
            or context.space_data.mode != 'TIMELINE'):
        return
    settings = scene.mvt
    if settings.mode == 'RIGID':
        body = current_rigid_body(scene)
        motion = _rigid_motion.get(scene.as_pointer(), {}).get(body.as_pointer()) if body else None
        if not settings.show_rigid_quality or not motion:
            return
        runs = motion.quality_runs
        palette = RIGID_QUALITY_COLORS
    else:
        point = current_point(scene)
        if not settings.show_quality or not point or not point.quality_runs:
            return
        runs = ((run.start, run.end, run.quality) for run in point.quality_runs)
        palette = QUALITY_COLORS
    view = region.view2d
    low, _ = view.region_to_view(0, 0)
    high, _ = view.region_to_view(region.width, 0)
    vertices, colors = [], []
    top = region.height - 1
    bottom = top - min(6, region.height // 3)
    for first, last, quality in runs:
        start, end = max(low, first - .5), min(high, last + .5)
        if end <= start:
            continue
        left, _ = view.view_to_region(start, 0, clip=False)
        right, _ = view.view_to_region(end, 0, clip=False)
        if right <= left:
            right = left + 1
        vertices.extend(((left, bottom), (right, bottom), (right, top),
                         (left, bottom), (right, top), (left, top)))
        colors.extend([palette[quality]] * 6)
    if vertices:
        shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        batch_for_shader(shader, 'TRIS', {"pos": vertices, "color": colors}).draw(shader)
    return len(vertices) // 6


def solved_markers_visible(settings):
    return settings.show_rigid_points if settings.mode == 'RIGID' else settings.show_point_markers


def viewport_previews(scene):
    settings = scene.mvt
    if settings.mode == 'RIGID':
        body = current_rigid_body(scene)
        items = (point for point, member in zip(settings.points, body.members)
                 if rigid_uses_point(body, point, member)) if body else ()
    else:
        items = (point for point in settings.points if point.visible)
    for item in items:
        preview = _preview.get(item.as_pointer())
        if (preview is None
                or _preview_frames.get(item.as_pointer()) != scene.frame_current_final):
            continue
        yield item, *preview


@lru_cache(maxsize=None)
def empty_outline(style):
    """Pairs of vertices for the supported Empty wire shapes, in local units."""
    xy = [(x, y, 0) for x, y in MARKER_CIRCLE]

    def loop(vertices):
        return [vertex for a, b in zip(vertices, vertices[1:] + vertices[:1]) for vertex in (a, b)]

    if style == 'CIRCLE':
        return loop(xy)
    if style == 'SPHERE':
        return loop(xy) + loop([(x, 0, y) for x, y in MARKER_CIRCLE]) + loop(
            [(0, x, y) for x, y in MARKER_CIRCLE])
    if style == 'CUBE':
        vertices = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        return [vertex for i, a in enumerate(vertices) for bit in (1, 2, 4)
                if not i & bit for vertex in (a, vertices[i | bit])]
    if style == 'CONE':
        base = [(x, y, -1) for x, y in MARKER_CIRCLE]
        return loop(base) + [vertex for i in (0, 6, 12, 18) for vertex in (base[i], (0, 0, 1))]
    if style == 'SINGLE_ARROW':
        return [(0, 0, 0), (0, 0, 1), (0, 0, 1), (.2, 0, .7),
                (0, 0, 1), (-.2, 0, .7), (0, 0, 1), (0, .2, .7),
                (0, 0, 1), (0, -.2, .7)]
    return ()


def show_preview_marker(context, point, position):
    output = point.output
    if (context.scene.mvt.mode == 'RIGID' or not point.drive_output or not output
            or not context.space_data.overlay.show_extras):
        return True
    if not output.visible_get(view_layer=context.view_layer, viewport=context.space_data):
        return True
    return (output.matrix_world.translation - position).length > 1e-5


def draw_viewport():
    context = bpy.context
    depth.draw_ray(context)
    if (not context.scene or not context.scene.mvt.show_overlays or not context.space_data.overlay.show_overlays):
        return
    settings = context.scene.mvt
    rigid = settings.mode == 'RIGID'
    lines, colors = [], []
    active_lines, active_colors = [], []
    shape = settings.marker_shape
    if shape in {'EMPTY', 'SPHERE', 'CUBE'} and context.region_data and solved_markers_visible(settings):
        active = current_point(context.scene)
        for item, result, _ in viewport_previews(context.scene):
            selected = item == active
            if not result or (not selected and not show_preview_marker(context, item, result[0])):
                continue
            position = result[0]
            if shape == 'EMPTY':
                output = item.output
                if not output:
                    continue
                outline = empty_outline(output.empty_display_type)
                transform = output.matrix_world.to_3x3() * output.empty_display_size
            else:
                region, view = context.region, context.region_data
                center = location_3d_to_region_2d(region, view, position)
                if center is None:
                    continue
                edge = center + Vector((settings.marker_size / 2, 0))
                radius = (region_2d_to_location_3d(region, view, edge, position) - position).length
                outline = empty_outline(shape)
                transform = Matrix.Scale(radius, 3)
            if selected:
                transform *= ACTIVE_POINT_SCALE
                vertices, vertex_colors = active_lines, active_colors
            else:
                vertices, vertex_colors = lines, colors
            vertices.extend(position + transform @ Vector(vertex) for vertex in outline)
            vertex_colors.extend([(*item.marker_color, 1)] * len(outline))
    if lines:
        shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        batch_for_shader(shader, 'LINES', {"pos": lines, "color": colors}).draw(shader)

    if active_lines:
        draw_polylines(active_lines, active_colors, ACTIVE_POINT_LINE_WIDTH)

    preview = current_rigid_preview(context.scene) if rigid else None
    if not preview or not preview.pose:
        return
    if settings.show_rigid_axes:
        location, rotation = preview.pose[:2]
        length = current_rigid_body(context.scene).rigid_axis_size * settings.rigid_axis_scale
        lines, colors = [], []
        for axis, color in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                               ((1, .2, .2, 1), (.3, 1, .3, 1), (.25, .6, 1, 1))):
            lines.extend((location, location + rotation @ (Vector(axis) * length)))
            colors.extend((color, color))
        draw_polylines(lines, colors, settings.rigid_axis_width)
    if settings.show_rigid_quality:
        lines, colors = [], []
        for point in settings.points:
            residual = preview.residuals.get(point.as_pointer())
            if residual and residual.distance >= 1e-6:
                lines.extend((residual.predicted, residual.reconstructed))
                colors.extend([(*point.marker_color, 1)] * 2)
        if lines:
            draw_polylines(lines, colors, 2.0)


def draw_polylines(lines, colors, width):
    shader = gpu.shader.from_builtin('POLYLINE_SMOOTH_COLOR')
    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    previous_blend = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        batch_for_shader(shader, 'LINES', {"pos": lines, "color": colors}).draw(shader)
    finally:
        gpu.state.blend_set(previous_blend)


def projected_ray(matrix, viewport, start, end):
    """Clip the 3D segment before projection, including at the near plane."""
    a = matrix @ Vector((*start, 1))
    b = matrix @ Vector((*end, 1))
    first, last = 0.0, 1.0
    for axis in range(3):
        for sign in (-1, 1):
            start_side = a.w + sign * a[axis]
            end_side = b.w + sign * b[axis]
            if start_side < 0 and end_side < 0:
                return None
            if start_side < 0:
                first = max(first, start_side / (start_side - end_side))
            elif end_side < 0:
                last = min(last, start_side / (start_side - end_side))
    if first >= last:
        return None
    clipped = (a.lerp(b, first), a.lerp(b, last))
    if any(point.w <= 1e-8 for point in clipped):
        return None
    width, height = viewport
    return tuple(Vector(((1 + point.x / point.w) * width / 2,
                         (1 + point.y / point.w) * height / 2)) for point in clipped)


def draw_view_rays(context, previews):
    settings = context.scene.mvt
    if not settings.tracker_overlay or settings.ray_opacity <= 0:
        return
    viewport = (context.region.width, context.region.height)
    matrix = context.region_data.perspective_matrix
    lines, colors = [], []
    for item, result, rays in previews:
        for index, (origin, direction, _), color in rays:
            custom = item.observations[index].get('_view_color')
            if custom is not None:
                color = custom
            # End at the solved depth on each ray to show disagreement.
            depth = max(.05, (result[0] - origin).dot(direction)) if result else 3.0
            segment = projected_ray(matrix, viewport, origin, origin + direction * depth)
            if not segment:
                continue
            start, end = segment
            delta = end - start
            length = delta.length
            if length < 1:
                continue
            begin = len(lines)
            if settings.ray_style == 'DASHED':
                direction_2d = delta / length
                for offset in range(0, int(length) + 1, 12):
                    if offset < length:
                        lines.extend((start + direction_2d * offset,
                                      start + direction_2d * min(offset + 7, length)))
            else:
                lines.extend(segment)
            colors.extend([(*color, settings.ray_opacity)] * (len(lines) - begin))
    if lines:
        draw_polylines(lines, colors, settings.ray_width)


def draw_markers():
    context = bpy.context
    if (not context.scene or not context.scene.mvt.show_overlays
            or not context.space_data.overlay.show_overlays or not context.region_data):
        return
    settings = context.scene.mvt
    previews = list(viewport_previews(context.scene))
    draw_view_rays(context, previews)
    if not solved_markers_visible(settings):
        return
    if settings.marker_shape in {'SPHERE', 'CUBE'}:
        return
    active = current_point(context.scene)
    active_lines, active_colors = [], []
    batches = {'TRIS': ([], []), 'LINES': ([], [])}
    for point, result, _ in previews:
        selected = point == active
        if not result or (not selected and not show_preview_marker(context, point, result[0])):
            continue
        shape = settings.marker_shape
        if shape == 'EMPTY':
            if point.output and empty_outline(point.output.empty_display_type):
                continue
            shape = 'SQUARE'
        center = location_3d_to_region_2d(context.region, context.region_data, result[0])
        if center is None:
            continue
        x, y = center
        radius = settings.marker_size / 2 * (ACTIVE_POINT_SCALE if selected else 1)
        if not (-radius <= x <= context.region.width+radius
                and -radius <= y <= context.region.height+radius):
            continue
        color = (*point.marker_color, 1)
        if shape == 'CROSS':
            vertices = [(x-radius, y), (x+radius, y), (x, y-radius), (x, y+radius)]
        elif shape == 'SQUARE':
            a, b, c, d = ((x-radius, y-radius), (x+radius, y-radius),
                          (x+radius, y+radius), (x-radius, y+radius))
            vertices = [a, b, c, a, c, d]
        else:
            circle = [(x+dx*radius, y+dy*radius) for dx, dy in MARKER_CIRCLE]
            edges = zip(circle, circle[1:] + circle[:1])
            vertices = [vertex for a, b in edges
                        for vertex in ((center, a, b) if shape == 'DOT' else (a, b))]
        if shape in {'DOT', 'SQUARE'}:
            positions, colors = batches['TRIS']
        elif selected:
            positions, colors = active_lines, active_colors
        else:
            positions, colors = batches['LINES']
        positions.extend(vertices)
        colors.extend([color] * len(vertices))
    for mode, (positions, colors) in batches.items():
        if positions:
            shader = gpu.shader.from_builtin('SMOOTH_COLOR')
            batch_for_shader(shader, mode, {"pos": positions, "color": colors}).draw(shader)
    if active_lines:
        draw_polylines(active_lines, active_colors, ACTIVE_POINT_LINE_WIDTH)


def new_empty(scene, name, role):
    obj = bpy.data.objects.new(name, None)
    scene.collection.objects.link(obj)
    obj['mvt_role'] = role
    obj.empty_display_type = 'SPHERE' if role == 'output' else 'PLAIN_AXES'
    obj.empty_display_size = 0.1 if role == 'output' else 0.025
    obj.hide_render = True
    return obj


def remove_managed(obj, role):
    if obj and obj.get('mvt_role') == role:
        bpy.data.objects.remove(obj, do_unlink=True)


def sync_inputs(scene):
    """Prepare native Follow Track constraints outside depsgraph handlers."""
    for point in scene.mvt.points:
        for obs in point.observations:
            if obs.mode != 'TRACK' or not obs.camera or not obs.clip:
                if obs.helper:
                    remove_managed(obs.helper, 'helper')
                continue
            if not obs.helper:
                obs.helper = new_empty(scene, 'MVT_Input_' + point.name, 'helper')
                obs.helper.hide_select = True
            helper = obs.helper
            # Parenting fixes pre-constraint depth at one camera-local unit,
            # even when the camera moves through the world origin.
            helper.parent = obs.camera
            helper.matrix_parent_inverse.identity()
            helper.location = (0, 0, -1)
            con = helper.constraints.get('MVT Follow Track')
            if con is None:
                con = helper.constraints.new('FOLLOW_TRACK')
                con.name = 'MVT Follow Track'
            con.use_active_clip = False
            con.clip = obs.clip
            con.camera = obs.camera
            con.object = obs.tracking_object
            con.track = obs.track
            con.use_3d_position = False
            con.use_undistorted_position = obs.undistort
            con.frame_method = 'STRETCH'


def film_size(data, aspect):
    horizontal = data.sensor_fit == 'HORIZONTAL' or (data.sensor_fit == 'AUTO' and aspect >= 1)
    sensor = data.sensor_height if data.sensor_fit == 'VERTICAL' else data.sensor_width
    scale = sensor / data.lens
    return (scale, scale / aspect) if horizontal else (scale * aspect, scale)


def observation_track(obs):
    tracking_object = obs.clip.tracking.objects.get(obs.tracking_object) if obs.clip else None
    return tracking_object.tracks.get(obs.track) if tracking_object else None


def observation_color(obs, index):
    custom = obs.get('_view_color')
    if custom is not None:
        return tuple(custom)
    track = observation_track(obs) if obs.mode == 'TRACK' else None
    if track and track.use_custom_color:
        return tuple(track.color)
    return VIEW_COLORS[index % len(VIEW_COLORS)]


def observation_ray(scene, obs, depsgraph):
    if not obs.enabled or obs.weight <= 0:
        return None, "Disabled / zero weight"
    if not obs.camera or obs.camera.type != 'CAMERA' or obs.camera.name not in scene.objects:
        return None, "Camera missing from scene"
    if obs.camera.data.type != 'PERSP':
        return None, "Use a perspective camera"
    weight = obs.weight
    if obs.mode == 'TRACK':
        if not obs.clip or not obs.helper:
            return None, "Choose clip and prepare inputs"
        track = observation_track(obs)
        if not track:
            return None, "Track not found"
        frame = scene.frame_current - obs.clip.frame_start + 1
        marker = track.markers.find_frame(frame, exact=True)
        if marker is None or marker.mute:
            return None, "Marker missing / muted"
        source = obs.helper
    else:
        source = obs.source
        if source is None or source.get('mvt_role'):
            return None, "Choose an input Empty"
    if source.name not in scene.objects:
        return None, "Input missing from scene"
    camera = obs.camera.evaluated_get(depsgraph)
    origin = camera.matrix_world.translation.copy()
    position = source.evaluated_get(depsgraph).matrix_world.translation
    direction = position - origin
    if direction.length < 1e-8:
        return None, "Input lies at camera origin"
    local = camera.matrix_world.inverted_safe() @ position
    if local.z >= -1e-8:
        return None, "Input is behind camera"
    if obs.mode == 'TRACK':
        # Follow Track supplies Blender's native lens undistortion, but its
        # final projection assumes scene aspect / horizontal sensor fit.
        # Recover the corrected UV and project using this clip's own aspect
        # and the actual evaluated camera film fit and shifts.
        data = camera.data
        aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x /
                  (scene.render.resolution_y * scene.render.pixel_aspect_y))
        half = data.sensor_width / (2 * data.lens)
        sx, sy = (1, 1 / aspect) if aspect > 1 else (aspect, 1)
        u = (local.x / -local.z / (half * sx) + 1) / 2 - data.shift_x
        v = (local.y / -local.z / (half * sy) + 1) / 2 - data.shift_y
        width, height = obs.clip.size
        if not width or not height:
            return None, "Clip dimensions unavailable"
        clip_aspect = width * obs.clip.tracking.camera.pixel_aspect / height
        sensor = data.sensor_height if data.sensor_fit == 'VERTICAL' else data.sensor_width
        half = sensor / (2 * data.lens)
        span_x, span_y = film_size(data, clip_aspect)
        corrected = Vector(((u-.5)*span_x + data.shift_x*2*half,
                            (v-.5)*span_y + data.shift_y*2*half, -1))
        direction = camera.matrix_world.to_quaternion() @ corrected
    return (origin, direction.normalized(), weight), "Valid"


def reprojection_error(scene, obs, ray, position, depsgraph):
    """Measure in the selected clip coordinates, or render pixels for an Empty."""
    origin, direction, _ = ray
    camera = obs.camera.evaluated_get(depsgraph)
    rotation = camera.matrix_world.to_quaternion().inverted()
    observed = rotation @ direction
    actual = rotation @ (position - origin)
    if actual.z >= -1e-8 or observed.z >= -1e-8:
        return None
    if obs.mode == 'TRACK':
        width, height = obs.clip.size
        aspect = width * obs.clip.tracking.camera.pixel_aspect / height
    else:
        render = scene.render
        ratio = render.resolution_percentage / 100
        width = max(1, int(render.resolution_x * ratio))
        height = max(1, int(render.resolution_y * ratio))
        aspect = (render.resolution_x * render.pixel_aspect_x /
                  (render.resolution_y * render.pixel_aspect_y))
    span_x, span_y = film_size(camera.data, aspect)
    delta = actual / -actual.z - observed / -observed.z
    return Vector((delta.x * width / span_x, delta.y * height / span_y)).length


def observation_depth(obs, frame):
    samples = obs.depth_samples
    key = obs.as_pointer()
    curve = _depth_curves.get(key)
    if curve is None or len(curve.frames) != len(samples):
        curve = prepare_depth_curve((sample.frame, sample.depth) for sample in samples)
        _depth_curves[key] = curve
    return interpolate_depth(curve, frame)


def solve_point(scene, point, depsgraph, allow_fallback=True, scan=None):
    rays, ray_observations, ray_indices, notes, cameras = [], [], [], [], set()
    anchor = None
    for index, obs in enumerate(point.observations):
        ray, note = observation_ray(scene, obs, depsgraph)
        if ray is not None:
            camera_id = obs.camera.as_pointer()
            if camera_id in cameras:
                note = "Duplicate camera ignored"
            else:
                cameras.add(camera_id)
                if obs.camera == point.main_camera:
                    anchor = len(rays)
                rays.append(ray)
                ray_observations.append(obs)
                ray_indices.append(index)
        notes.append(note)
    try:
        position, error, angle = intersect_rays(rays, point.min_angle, point.max_error, anchor=anchor)
        result = (Vector(position), error, angle, 2)
        message = f"{len(rays)} views | RMS {error:.5g} | angle {angle:.2f} deg"
        if point.main_camera:
            message = ('Main camera locked | ' if anchor is not None else 'Main camera missing | ') + message
    except ValueError as exc:
        result, message = None, str(exc)
    if len(rays) == 1 and allow_fallback and point.missing_mode == 'RAY_DEPTH':
        obs = ray_observations[0]
        depth = (observation_depth(obs, scene.frame_current + scene.frame_subframe)
                 if obs.reference_camera == obs.camera else None)
        if depth is not None:
            origin, direction, _ = rays[0]
            inverse = obs.camera.evaluated_get(depsgraph).matrix_world.inverted_safe()
            local_direction = inverse.to_3x3() @ direction
            if local_direction.z < -1e-8:
                position = origin + direction * (depth / -local_direction.z)
                result = (position, -1.0, 0.0, 1)
                message = 'Single view | following ray, automatic depth'
        else:
            message = 'Single view | no multi-view depth available; Update inputs'
    if scan is not None:
        scan.append((len(rays), ray_indices[0] if len(rays) == 1 else None))
    else:
        _preview[point.as_pointer()] = (result, [(index, ray, observation_color(obs, index))
                                               for index, ray, obs in zip(ray_indices, rays, ray_observations)])
        _preview_frames[point.as_pointer()] = scene.frame_current_final
        if result:
            for ray, obs, index in zip(rays, ray_observations, ray_indices):
                pixels = reprojection_error(scene, obs, ray, result[0], depsgraph)
                notes[index] = (f"Reprojection: {pixels:.2f} px" if pixels is not None
                                else "Reprojection unavailable")
        _status[point.as_pointer()] = (message, notes, result is not None, scene.frame_current_final)
    return result


def prepare_depths(scene, context):
    """Sample true multi-view solves once, outside evaluation handlers.

    Persist camera-space depths so random scrubbing and reopening use the same
    surrounding-frame interpolation. Never feed estimated positions back in.
    """
    old_frame, old_subframe = scene.frame_current, scene.frame_subframe
    points = list(scene.mvt.points)
    if not points:
        return
    collected = {p.as_pointer(): [[] for obs in p.observations] for p in points}
    coverage = {p.as_pointer(): [] for p in points}
    try:
        bake_start, bake_end = bake_range(scene)
        start = min(scene.frame_start, bake_start)
        end = max(scene.frame_end, bake_end)
        for frame in range(start, end+1):
            scene.frame_set(frame)
            context.view_layer.update()
            graph = context.evaluated_depsgraph_get()
            for point in points:
                frame_scan = []
                result = solve_point(scene, point, graph, allow_fallback=False, scan=frame_scan)
                count, single = frame_scan[0]
                coverage[point.as_pointer()].append((frame, count, single, result is not None))
                if result is None:
                    continue
                if point.missing_mode != 'RAY_DEPTH':
                    continue
                for index, obs in enumerate(point.observations):
                    if obs.camera and obs.camera.name in scene.objects:
                        inverse = obs.camera.evaluated_get(graph).matrix_world.inverted_safe()
                        depth = -(inverse @ result[0]).z
                        if depth > 0:
                            collected[point.as_pointer()][index].append((frame, depth))
        for point in points:
            samples = collected[point.as_pointer()]
            for index, obs in enumerate(point.observations):
                obs.depth_samples.clear()
                obs.reference_camera = obs.camera
                _depth_curves[obs.as_pointer()] = prepare_depth_curve(samples[index])
                for frame, depth in samples[index]:
                    sample = obs.depth_samples.add()
                    sample.frame, sample.depth = frame, depth
            point.quality_runs.clear()
            previous = None
            for frame, count, single, solved in coverage[point.as_pointer()]:
                if solved:
                    quality = min(3, count)
                elif single is not None and samples[single]:
                    quality = 1
                else:
                    quality = 4 if count else 0
                if previous is None or previous.quality != quality:
                    previous = point.quality_runs.add()
                    previous.start, previous.quality = frame, quality
                previous.end = frame
    finally:
        scene.frame_set(old_frame, subframe=old_subframe)
        context.view_layer.update()
    redraw_editors()


def observation_dependencies(scene, *, include_inactive=False):
    pending = [obj for point in scene.mvt.points for obs in point.observations
               for obj in ((obs.camera, obs.source) if obs.mode == 'EMPTY' else (obs.camera,)) if obj]
    dependencies = set()
    while pending:
        obj = pending.pop()
        if obj in dependencies:
            continue
        dependencies.add(obj)
        if obj.parent:
            pending.append(obj.parent)
        for constraint in obj.constraints:
            if not include_inactive and (constraint.mute or constraint.influence <= 0):
                continue
            for field in ('target', 'pole_target', 'space_object'):
                target = getattr(constraint, field, None)
                if isinstance(target, bpy.types.Object):
                    pending.append(target)
            if constraint.type == 'ARMATURE':
                pending.extend(item.target for item in constraint.targets if item.target)
    return dependencies


def update_points(scene, depsgraph, automatic=False):
    if scene.mvt.mode == 'RIGID':
        settings = scene.mvt
        bodies = list(settings.rigid_bodies)
        points = {point.as_pointer(): point for body in bodies
                  for point, member in zip(settings.points, body.members) if rigid_uses_point(body, point, member)}
        results = {key: solve_point(scene, point, depsgraph) for key, point in points.items()}
        previews = {}
        for body in bodies:
            pose = solve_rigid_frame(scene, depsgraph, results, body=body)
            drive_error = drive_rigid_output(scene, body, pose) if pose and body.rigid_drive_output else None
            residuals = rigid_point_residuals(body, pose, results)
            previews[body.as_pointer()] = RigidPreview(scene.frame_current_final, pose, drive_error, residuals)
        _rigid_preview[scene.as_pointer()] = previews
        return
    assigned = {}
    for point in scene.mvt.points:
        if point.output:
            key = point.output.as_pointer()
            assigned[key] = assigned.get(key, 0) + 1
    inputs = observation_dependencies(scene) if assigned else set()
    for point in scene.mvt.points:
        obj = point.output
        drives_output = (point.drive_output and obj and output_poll(point, obj)
                         and obj.name in scene.objects and assigned[obj.as_pointer()] == 1
                         and obj not in inputs)
        if automatic and not drives_output and not (scene.mvt.show_overlays and point.visible):
            continue
        result = solve_point(scene, point, depsgraph)
        if drives_output:
            state = result[3] if result else 0
            valid = int(state == 2)
            if obj.get('mvt_valid') != valid:
                obj['mvt_valid'] = valid
            if obj.get('mvt_state') != state:
                obj['mvt_state'] = state
            if result:
                position, error, angle, state = result
                if (obj.matrix_world.translation - position).length > 1e-7:
                    matrix = obj.matrix_world.copy()
                    matrix.translation = position
                    obj.matrix_world = matrix
                if obj.get('mvt_ray_rms') != error:
                    obj['mvt_ray_rms'] = error


def live_handler(scene, depsgraph=None, automatic=False):
    global _busy
    if _busy or not hasattr(scene, 'mvt') or not scene.mvt.points:
        return
    _busy = True
    try:
        update_points(scene, depsgraph or bpy.context.evaluated_depsgraph_get(), automatic=automatic)
    finally:
        _busy = False


def refresh_frame():
    scene = bpy.context.scene
    if scene and scene.mvt.auto_update and not bpy.app.is_job_running('RENDER'):
        live_handler(scene, automatic=True)
        redraw_editors()
    return None


@persistent
def queue_frame_refresh(scene, _depsgraph=None):
    if (_busy or bpy.app.is_job_running('RENDER') or scene != bpy.context.scene
            or not scene.mvt.auto_update or not scene.mvt.points):
        return
    if not bpy.app.timers.is_registered(refresh_frame):
        bpy.app.timers.register(refresh_frame, first_interval=0)


def configure_frame_handler():
    handlers = bpy.app.handlers.frame_change_post
    if any(scene.mvt.auto_update and scene.mvt.points for scene in bpy.data.scenes):
        if queue_frame_refresh not in handlers:
            handlers.append(queue_frame_refresh)
    else:
        if queue_frame_refresh in handlers:
            handlers.remove(queue_frame_refresh)
        for callback in (refresh_settings, refresh_frame):
            if bpy.app.timers.is_registered(callback):
                bpy.app.timers.unregister(callback)


def initialize_auto_update():
    migrate_scene_settings()
    configure_frame_handler()
    schedule_sync()
    return None


def refresh_settings():
    return sync_timer(prepare=False, automatic=True)


def sync_timer(prepare=True, automatic=False):
    global _busy
    if _busy:
        return 0.1
    if not hasattr(bpy.types.Scene, 'mvt'):
        return None
    _busy = True
    try:
        scene = bpy.context.scene
        if not scene or (automatic and (not scene.mvt.auto_update or bpy.app.is_job_running('RENDER'))):
            return None
        sync_inputs(scene)
        bpy.context.view_layer.update()
        if prepare:
            prepare_depths(scene, bpy.context)
        if prepare and scene.mvt.mode == 'RIGID':
            collect_rigid_motion(scene, bpy.context)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        update_points(scene, depsgraph, automatic=automatic)
        redraw_editors()
    finally:
        _busy = False
    return None


@persistent
def clear_analysis_caches(_):
    _depth_curves.clear()
    _rigid_motion.clear()
    _rigid_preview.clear()


@persistent
def load_handler(_):
    _status.clear()
    _preview.clear()
    _preview_frames.clear()
    _depth_curves.clear()
    _rigid_preview.clear()
    _rigid_motion.clear()
    migrate_scene_settings()
    for scene in bpy.data.scenes:
        settings = scene.mvt
        if (settings.points and scene.is_editable and not settings.is_property_set('use_custom_range')
                and (settings.is_property_set('frame_start') or settings.is_property_set('frame_end'))):
            settings["use_custom_range"] = True
    subscribe_preview_range()
    configure_frame_handler()
    schedule_sync()


def migrate_rigid_body(settings):
    if settings.rigid_bodies_migrated:
        return
    settings['rigid_bodies_migrated'] = True
    fields = [key for key in MVT_RigidBody.__annotations__ if key.startswith('rigid_')]
    if settings.rigid_bodies or not (any(key in settings for key in fields)
                                    or any(key in point for point in settings.points for key in MVT_RigidMember.__annotations__)):
        return
    body = settings.rigid_bodies.add()
    body.name = 'Rigid Body 1'
    for key in fields:
        if key in settings:
            body[key] = settings[key]
    for point in settings.points:
        member = body.members.add()
        for key in MVT_RigidMember.__annotations__:
            if key in point:
                member[key] = point[key]
    for key in fields:
        if key in settings:
            del settings[key]
    for point in settings.points:
        for key in MVT_RigidMember.__annotations__:
            if key in point:
                del point[key]


def migrate_scene_settings():
    for scene in bpy.data.scenes:
        if not scene.is_editable:
            continue
        settings = scene.mvt
        migrate_rigid_body(settings)
        active_point = current_point(scene)
        if active_point and not settings.is_property_set('marker_shape'):
            style = active_point.get('marker_shape')
            if style in range(5):
                settings['marker_shape'] = style
        for point in settings.points:
            if 'live' in point:
                # Old files could disable preview while Drive Output remained set.
                if not point['live']:
                    point['drive_output'] = False
                del point['live']


class MVT_OT_point_add(bpy.types.Operator):
    bl_idname = 'mvt.point_add'
    bl_label = 'Add 3D Point'
    bl_options = {'REGISTER', 'UNDO'}
    copy_views: BoolProperty(default=False)

    def execute(self, context):
        scene = context.scene
        settings = scene.mvt
        template_index = settings.active_point if current_point(scene) else None
        first_point = not settings.points
        if first_point:
            settings["use_custom_range"] = settings.use_custom_range
        point = settings.points.add()
        for body in settings.rigid_bodies:
            body.members.add()['rigid_use'] = len(settings.rigid_bodies) == 1
        template = settings.points[template_index] if template_index is not None else None
        point.name = f'Point {len(settings.points):02d}'
        point.drive_output = False
        if template and self.copy_views:
            point.point_group = template.point_group
            point.main_camera = template.main_camera
            point.missing_mode = template.missing_mode
            point.min_angle, point.max_error = template.min_angle, template.max_error
            for original in template.observations:
                view = point.observations.add()
                for field in ('name', 'mode', 'camera', 'clip', 'tracking_object', 'weight',
                              'enabled', 'undistort', 'expanded'):
                    setattr(view, field, getattr(original, field))
                if '_view_color' in original:
                    view['_view_color'] = tuple(original['_view_color'])
        else:
            add_observation(point)
            add_observation(point)
        settings.active_point = len(settings.points) - 1
        if first_point:
            settings.show_overlays = True
            settings.show_quality = True
            settings.tracker_overlay = True
            settings.auto_update = True
        schedule_sync()
        return {'FINISHED'}


def add_observation(point):
    view = point.observations.add()
    view.name = f'View {len(point.observations)}'
    # Keep the RNA default for existing files with an unsaved default value.
    view.undistort = False


class MVT_OT_point_remove(bpy.types.Operator):
    bl_idname = 'mvt.point_remove'
    bl_label = 'Remove 3D Point'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        point = current_point(context.scene)
        if point:
            _rigid_preview.pop(context.scene.as_pointer(), None)
            _rigid_motion.pop(context.scene.as_pointer(), None)
            for obs in point.observations:
                _depth_curves.pop(obs.as_pointer(), None)
                remove_managed(obs.helper, 'helper')
            if point.output and point.output.get('mvt_role') == 'output':
                point.output['mvt_role'] = 'baked' if point.output.get('mvt_baked') else 'detached'
            _preview.pop(point.as_pointer(), None)
            _preview_frames.pop(point.as_pointer(), None)
            _status.pop(point.as_pointer(), None)
            settings = context.scene.mvt
            for body in settings.rigid_bodies:
                body.members.remove(settings.active_point)
            settings.points.remove(settings.active_point)
            schedule_sync(self, context)
            settings.active_point = max(0, min(settings.active_point, len(settings.points) - 1))
            if not settings.points:
                settings.auto_update = False
        return {'FINISHED'}


class MVT_OT_observation(bpy.types.Operator):
    bl_idname = 'mvt.observation'
    bl_label = 'Edit Observations'
    bl_options = {'REGISTER', 'UNDO'}
    remove: BoolProperty(default=False)
    index: IntProperty(default=-1)

    def execute(self, context):
        point = current_point(context.scene)
        if not point:
            return {'CANCELLED'}
        if self.remove and 0 <= self.index < len(point.observations):
            obs = point.observations[self.index]
            _depth_curves.pop(obs.as_pointer(), None)
            remove_managed(obs.helper, 'helper')
            point.observations.remove(self.index)
            _preview.pop(point.as_pointer(), None)
            _preview_frames.pop(point.as_pointer(), None)
            _status.pop(point.as_pointer(), None)
        elif not self.remove:
            add_observation(point)
        update_point_input(point, context)
        return {'FINISHED'}


class MVT_OT_expand_views(bpy.types.Operator):
    bl_idname = 'mvt.expand_views'
    bl_label = 'Expand or Collapse All Views'

    @classmethod
    def description(cls, context, properties):
        point = current_point(context.scene)
        if point and all(obs.expanded for obs in point.observations):
            return 'Collapse all views for the active point'
        return 'Expand all views for the active point'

    def execute(self, context):
        point = current_point(context.scene)
        if not point or not point.observations:
            return {'CANCELLED'}
        expanded = not all(observation.expanded for observation in point.observations)
        for observation in point.observations:
            observation.expanded = expanded
        redraw_editors()
        return {'FINISHED'}


class MVT_OT_update(bpy.types.Operator):
    bl_idname = 'mvt.update'
    bl_label = 'Manual Update'
    bl_description = 'Evaluate the current frame and rebuild depth interpolation and timeline quality'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        sync_timer()
        return {'FINISHED'}


class MVT_OT_bake(bpy.types.Operator):
    bl_idname = 'mvt.bake'
    bl_label = 'Bake Active Point'
    bl_description = 'Bake motion to output Empties, replacing keys inside the bake range'
    bl_options = {'REGISTER', 'UNDO'}
    scope: EnumProperty(items=[
        ('POINT', 'Active Point', 'Bake the active point'),
        ('VISIBLE', 'Visible All', 'Bake all points with their eye icon enabled'),
    ], default='POINT')

    def execute(self, context):
        global _busy
        scene = context.scene
        point = current_point(scene)
        if point is None:
            self.report({'ERROR'}, 'Choose a point')
            return {'CANCELLED'}
        points = ([point] if self.scope == 'POINT' else
                  [item for item in scene.mvt.points if item.visible])
        if not points:
            self.report({'WARNING'}, 'No visible points')
            return {'CANCELLED'}
        outputs = {item.output for item in points if item.output}
        # A constraint can be inactive now and contribute later in the bake range.
        inputs = observation_dependencies(scene, include_inactive=True) if outputs else set()
        for item in points:
            error = bake_target_error(scene, item, outputs, inputs)
            if error:
                self.report({'ERROR'}, f'{item.name}: {error}')
                return {'CANCELLED'}
        start, end = bake_range(scene)
        old_frame, old_subframe = scene.frame_current, scene.frame_subframe
        samples = {item.as_pointer(): [] for item in points}
        _busy = True
        try:
            sync_inputs(scene)
            prepare_depths(scene, context)
            for frame in range(start, end + 1):
                scene.frame_set(frame)
                context.view_layer.update()
                graph = context.evaluated_depsgraph_get()
                for item in points:
                    result = solve_point(scene, item, graph, scan=[])
                    obj = item.output
                    if result and obj:
                        evaluated = obj.evaluated_get(graph)
                        position = result[0].copy()
                        if obj.parent:
                            parent = obj.parent.evaluated_get(graph).matrix_world @ evaluated.matrix_parent_inverse
                            position = parent.inverted_safe() @ position
                        result = (position - evaluated.delta_location, *result[1:])
                    samples[item.as_pointer()].append((frame, result))
        finally:
            scene.frame_set(old_frame, subframe=old_subframe)
            _busy = False
        ready = [item for item in points if any(result for _, result in samples[item.as_pointer()])]
        if not ready:
            self.report({'ERROR'}, 'No valid frames; output animation was not changed')
            return {'CANCELLED'}
        _busy = True
        try:
            for item in ready:
                write_bake(scene, item, samples[item.as_pointer()], start, end)
            if self.scope == 'VISIBLE':
                scene.mvt.show_overlays = False
            scene.frame_set(old_frame, subframe=old_subframe)
        finally:
            _busy = False
        live_handler(scene, automatic=True)
        message = f'Baked {len(ready)} point(s), frames {start}–{end}'
        skipped = [item.name for item in points if item not in ready]
        if skipped:
            self.report({'WARNING'}, message + '; no valid frames for ' + ', '.join(skipped))
        else:
            self.report({'INFO'}, message)
        return {'FINISHED'}


BAKE_PATHS = {'location', '["mvt_valid"]', '["mvt_state"]', '["mvt_ray_rms"]'}


def bake_target_error(scene, point, outputs, inputs=None):
    obj = point.output
    if obj is None:
        return None
    if not output_poll(point, obj) or obj.name not in scene.objects:
        return 'Choose an editable Empty in this scene'
    if any(other != point and other.output == obj for other in scene.mvt.points):
        return 'This Empty is assigned to multiple points'
    if obj in (observation_dependencies(scene, include_inactive=True) if inputs is None else inputs):
        return 'The output must not move the cameras or observation inputs'
    if obj.parent and obj.parent_type != 'OBJECT':
        return 'Only object parenting is supported for bake targets'
    parent = obj.parent
    while parent:
        if parent in outputs:
            return 'Bake parent and child outputs separately'
        parent = parent.parent
    if any(not constraint.mute for constraint in obj.constraints):
        return 'Mute or remove the output constraints before baking'
    animation = obj.animation_data
    if animation and (any(not track.mute for track in animation.nla_tracks)
                      or any(curve.data_path in BAKE_PATHS for curve in animation.drivers)):
        return 'Disable NLA tracks and drivers on baked channels'
    if animation and animation.action and any(curve.lock or curve.mute or curve.modifiers or len(curve.sampled_points)
                                              for curve in output_curves(obj) if curve.data_path in BAKE_PATHS):
        return 'Unlock and enable baked channels and remove their modifiers or sampled curves'
    return None


def write_bake(scene, point, samples, start, end):
    if point.output is None:
        point.output = new_empty(scene, 'MVT_' + point.name, 'output')
    obj = point.output
    point.drive_output = False
    obj['mvt_baked'] = True
    # Only replace generated channels within the requested range. Preserve
    # other transforms, custom channels and keys outside that range.
    clear_bake_keys(obj, BAKE_PATHS, start, end)
    for frame, result in samples:
        state = result[3] if result else 0
        obj['mvt_valid'] = int(state == 2)
        obj.keyframe_insert(data_path='["mvt_valid"]', frame=frame, group='Quality')
        obj['mvt_state'] = state
        obj.keyframe_insert(data_path='["mvt_state"]', frame=frame, group='Quality')
        if result:
            obj.location = result[0]
            obj.keyframe_insert(data_path='location', frame=frame, group='Motion')
            obj['mvt_ray_rms'] = result[1]
            obj.keyframe_insert(data_path='["mvt_ray_rms"]', frame=frame, group='Quality')
    set_bake_interpolation(obj, BAKE_PATHS, {'location'}, start, end)


def output_curves(obj):
    animation = obj.animation_data
    if not animation or not animation.action:
        return
    action = animation.action
    if not HAS_ACTION_SLOTS:
        yield from action.fcurves
        return
    slot = animation.action_slot
    if slot:
        for layer in action.layers:
            for strip in layer.strips:
                if strip.type == 'KEYFRAME':
                    bag = strip.channelbag(slot)
                    if bag:
                        yield from bag.fcurves


def clear_bake_keys(obj, paths, start, end):
    animation = obj.animation_data
    if animation and animation.action and (animation.action.users > 1 or animation.action.library):
        animation.action = animation.action.copy()
    for curve in output_curves(obj):
        if curve.data_path not in paths:
            continue
        for index in range(len(curve.keyframe_points) - 1, -1, -1):
            if start <= curve.keyframe_points[index].co.x <= end:
                curve.keyframe_points.remove(curve.keyframe_points[index], fast=True)
        curve.update()


def set_bake_interpolation(obj, paths, motion_paths, start, end):
    for curve in output_curves(obj):
        if curve.data_path in paths:
            for key in curve.keyframe_points:
                if start <= key.co.x <= end:
                    key.interpolation = 'LINEAR' if curve.data_path in motion_paths else 'CONSTANT'


def rigid_target_error(scene, body, *, baking=False):
    obj = body.rigid_target if body else None
    if not obj or not obj.is_editable or obj.name not in scene.objects:
        return 'Choose an editable output object in this scene'
    if any(other != body and other.rigid_target == obj for other in scene.mvt.rigid_bodies):
        return 'Choose a different output object for each rigid body'
    if obj.parent:
        return 'Use an unparented output object'
    if obj.get('mvt_role') == RIGID_DRIVER_ROLE:
        return 'Choose an output separate from the rigid motion helper'
    binding = rigid_binding(obj)
    driver = binding.target if binding else None
    if any(not constraint.mute and constraint != binding for constraint in obj.constraints):
        return 'Mute or remove other constraints on the output object'
    for point in scene.mvt.points:
        if obj == point.output:
            return 'Choose an output separate from the individual point outputs'
    inputs = observation_dependencies(scene, include_inactive=baking)
    if obj in inputs or driver in inputs:
        return 'The output must not move the cameras or observation inputs'
    return None


def object_rotation_path(obj):
    return {'QUATERNION': 'rotation_quaternion', 'AXIS_ANGLE': 'rotation_axis_angle'}.get(
        obj.rotation_mode, 'rotation_euler')


def assign_rigid_rotation(obj, rotation, path, prior_euler=None):
    if path == 'rotation_euler':
        euler = (rotation.to_euler(obj.rotation_mode, prior_euler) if prior_euler is not None
                 else rotation.to_euler(obj.rotation_mode))
        obj.rotation_euler = euler
        return euler
    if path == 'rotation_quaternion':
        obj.rotation_quaternion = rotation
    else:
        axis, angle = rotation.to_axis_angle()
        obj.rotation_axis_angle = (angle, *axis)
    return None


RIGID_DRIVER_ROLE = 'rigid_motion'
RIGID_BINDING_NAME = 'Witness Solver Rigid Motion'
RIGID_QUALITY_PATHS = {'["mvt_rigid_state"]', '["mvt_rigid_estimated"]', '["mvt_rigid_rms"]'}


def rigid_binding(obj):
    for constraint in obj.constraints:
        if constraint.type == 'CHILD_OF' and constraint.name.startswith(RIGID_BINDING_NAME):
            driver = constraint.target
            if not driver or driver.get('mvt_role') == RIGID_DRIVER_ROLE:
                return constraint
    return None


def ensure_rigid_binding(scene, obj):
    binding = rigid_binding(obj)
    if binding and binding.target and binding.target.name in scene.objects:
        return binding
    driver = new_empty(scene, f'MVT Motion - {obj.name}', RIGID_DRIVER_ROLE)
    driver.rotation_mode = 'QUATERNION'
    driver.hide_set(True)
    if binding is None:
        binding = obj.constraints.new('CHILD_OF')
        binding.name = RIGID_BINDING_NAME
    binding.target = driver
    binding.inverse_matrix = Matrix.Identity(4)
    binding.set_inverse_pending = False
    return binding


def restore_legacy_rigid_base(settings, obj):
    if settings.rigid_drive_base_target != obj:
        return
    if settings.rigid_drive_output or is_held_rigid_pose(settings, obj):
        obj.location = settings.rigid_drive_base_location
        assign_rigid_rotation(obj, Quaternion(settings.rigid_drive_base_rotation), object_rotation_path(obj))
    clear_rigid_drive_base(settings)


def direct_rigid_bake(obj):
    return any(
        curve.data_path == '["mvt_rigid_state"]' for curve in output_curves(obj))


def ensure_rigid_reference_location(scene, context, settings):
    if settings.rigid_reference_has_location:
        return True

    # Earlier files stored the orientation and each point's offset, but not the pivot.
    frame, subframe = scene.frame_current, scene.frame_subframe
    at_reference = (frame == settings.rigid_captured_frame and subframe == settings.rigid_captured_subframe)
    rotation = Quaternion(settings.rigid_rotation)
    pivots = []
    try:
        if not at_reference:
            scene.frame_set(settings.rigid_captured_frame, subframe=settings.rigid_captured_subframe)
        context.view_layer.update()
        graph = context.evaluated_depsgraph_get()
        for point, member in zip(scene.mvt.points, settings.members):
            if member.rigid_has_reference:
                result = solve_point(scene, point, graph, allow_fallback=False, scan=[])
                if result:
                    pivots.append(result[0] - rotation @ Vector(member.rigid_reference))
    finally:
        if not at_reference:
            scene.frame_set(frame, subframe=subframe)
            context.view_layer.update()
    if not pivots:
        return False
    settings.rigid_reference_location = sum(pivots, Vector((0, 0, 0))) / len(pivots)
    settings.rigid_reference_has_location = True
    return True


def rigid_motion_delta(settings, pose):
    position, rotation = pose[:2]
    delta_rotation = rotation @ Quaternion(settings.rigid_rotation).inverted()
    reference_offset = Vector(settings.rigid_reference_driver_location) - Vector(settings.rigid_reference_location)
    return (position + delta_rotation @ reference_offset,
            delta_rotation @ Quaternion(settings.rigid_reference_driver_rotation))


def drive_rigid_output(scene, settings, pose):
    error = rigid_target_error(scene, settings)
    if error:
        return error
    obj = settings.rigid_target
    if direct_rigid_bake(obj):
        return 'Output already has a direct bake; use an unbaked action for live driving'
    if not ensure_rigid_reference_location(scene, bpy.context, settings):
        return 'Set the reference pose again to recover its pivot'
    restore_legacy_rigid_base(settings, obj)
    binding = ensure_rigid_binding(scene, obj)
    driver = binding.target
    position, rotation = rigid_motion_delta(settings, pose)
    if (driver.location - position).length_squared > 1e-14:
        driver.location = position
    current = driver.rotation_quaternion
    if current.dot(rotation) < 0:
        rotation.negate()
    if (Vector(current) - Vector(rotation)).length_squared > 1e-14:
        driver.rotation_quaternion = rotation
    if binding.mute:
        binding.mute = False
    return None


class MVT_OT_rigid_body_add(bpy.types.Operator):
    bl_idname = 'mvt.rigid_body_add'
    bl_label = 'Add Rigid Body'
    bl_options = {'UNDO'}

    def execute(self, context):
        settings = context.scene.mvt
        migrate_rigid_body(settings)
        names = {body.name for body in settings.rigid_bodies}
        number = len(names) + 1
        while f'Rigid Body {number}' in names:
            number += 1
        body = settings.rigid_bodies.add()
        body.name = f'Rigid Body {number}'
        for _ in settings.points:
            body.members.add()['rigid_use'] = len(settings.rigid_bodies) == 1
        settings.active_rigid_body = len(settings.rigid_bodies) - 1
        return {'FINISHED'}


class MVT_OT_rigid_body_remove(bpy.types.Operator):
    bl_idname = 'mvt.rigid_body_remove'
    bl_label = 'Remove Active Rigid Body'
    bl_description = 'Remove the active rigid setup and its live binding. The output and any baked keys are kept'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and current_rigid_body(context.scene) is not None

    def execute(self, context):
        scene = context.scene
        settings = scene.mvt
        body = current_rigid_body(scene)
        target = body.rigid_target
        if target and not any(other != body and other.rigid_target == target for other in settings.rigid_bodies):
            remove_rigid_binding(target, rigid_binding(target))
        _rigid_preview.get(scene.as_pointer(), {}).pop(body.as_pointer(), None)
        _rigid_motion.get(scene.as_pointer(), {}).pop(body.as_pointer(), None)
        settings.rigid_bodies.remove(settings.active_rigid_body)
        settings.active_rigid_body = max(0, min(settings.active_rigid_body, len(settings.rigid_bodies) - 1))
        redraw_editors()
        return {'FINISHED'}


class MVT_OT_rigid_point_toggle(bpy.types.Operator):
    bl_idname = 'mvt.rigid_point_toggle'
    bl_label = 'Toggle Rigid Point'
    bl_description = 'Include or exclude this point for the active rigid body'
    bl_options = {'UNDO'}

    index: IntProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=-1)

    def execute(self, context):
        scene = context.scene
        body = current_rigid_body(scene)
        if not body or not body.point_group.strip() or not 0 <= self.index < len(body.members):
            return {'CANCELLED'}
        point = scene.mvt.points[self.index]
        member = body.members[self.index]
        include = not rigid_uses_point(body, point, member)
        if include == point_in_group(point, body.point_group):
            member.group_use = 'AUTO'
        else:
            member.group_use = 'INCLUDE' if include else 'EXCLUDE'
        if include and rigid_reference_valid(body) and not member.rigid_has_reference:
            self.report({'INFO'}, 'Set Reference Pose to add this point to the solve')
        return {'FINISHED'}


class MVT_OT_rigid_add_output(bpy.types.Operator):
    bl_idname = 'mvt.rigid_add_output'
    bl_label = 'Create Rigid Body Empty'
    bl_description = 'Create a pose output at the 3D cursor'
    bl_options = {'UNDO'}

    def execute(self, context):
        scene = context.scene
        body = current_rigid_body(scene)
        if body is None or body.rigid_target:
            return {'CANCELLED'}
        obj = new_empty(scene, 'MVT_Rigid_Body', 'rigid')
        obj.location = scene.cursor.location
        obj.rotation_mode = 'QUATERNION'
        obj.empty_display_size = .25
        body.rigid_target = obj
        return {'FINISHED'}


def distinct_reference_points(offsets):
    values = list(offsets)
    return bool(values) and any((offset - values[0]).length >= 1e-6 for offset in values[1:])


class MVT_OT_rigid_capture(bpy.types.Operator):
    bl_idname = 'mvt.rigid_capture'
    bl_label = 'Set Reference Pose'
    bl_description = 'Set the rigid reference from the current frame and the visible output transform'
    bl_options = {'UNDO'}

    def execute(self, context):
        global _busy
        scene = context.scene
        settings = current_rigid_body(scene)
        error = rigid_target_error(scene, settings)
        if error:
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        frame, subframe = scene.frame_current, scene.frame_subframe
        obj = settings.rigid_target
        binding = rigid_binding(obj)
        reference_exists = rigid_reference_valid(settings)
        offsets = {}
        reused = 0
        _busy = True
        try:
            restore_legacy_rigid_base(settings, obj)
            sync_inputs(scene)
            context.view_layer.update()
            graph = context.evaluated_depsgraph_get()
            target = obj.evaluated_get(graph)
            pivot = target.matrix_world.translation
            rotation = target.matrix_world.to_quaternion()
            inverse = rotation.inverted()
            driver_position, driver_rotation = Vector((0, 0, 0)), Quaternion()
            if binding and binding.target and not binding.mute:
                # The newly captured world pose already includes this transform.
                driver_matrix = binding.target.evaluated_get(graph).matrix_world
                driver_position = driver_matrix.translation
                driver_rotation = driver_matrix.to_quaternion()
            location = obj.location.copy()
            path = object_rotation_path(obj)
            local_rotation = getattr(obj, path)[:]
            points = list(zip(scene.mvt.points, settings.members))
            for point, member in points:
                if rigid_uses_point(settings, point, member) and member.rigid_weight > 0:
                    result = solve_point(scene, point, graph, allow_fallback=False, scan=[])
                    if result:
                        offsets[point.as_pointer()] = inverse @ (result[0] - pivot)

            has_measurements = distinct_reference_points(offsets.values())
            if reference_exists:
                missing = [(point, member) for point, member in points if member.rigid_has_reference
                           and (not has_measurements or point.as_pointer() not in offsets)]
                if missing:
                    if ((settings.rigid_stabilize or settings.rigid_fill_gaps)
                            and settings.as_pointer() not in _rigid_motion.get(scene.as_pointer(), {})):
                        collect_rigid_motion(scene, context, body=settings)
                        obj.location = location
                        setattr(obj, path, local_rotation)
                        context.view_layer.update()
                        graph = context.evaluated_depsgraph_get()
                    pose = solve_rigid_frame(scene, graph, body=settings)
                    if pose:
                        if not has_measurements:
                            offsets.clear()
                        solved_pivot, solved_rotation = pose[:2]
                        for point, member in missing:
                            world = solved_pivot + solved_rotation @ Vector(member.rigid_reference)
                            offsets[point.as_pointer()] = inverse @ (world - pivot)
                        reused = len(missing)
        finally:
            _busy = False

        if not distinct_reference_points(offsets.values()):
            message = ('No usable pose at this frame. Move to a solved frame to update the reference'
                       if reference_exists else 'Initial reference needs two distinct multi-view points at this frame')
            self.report({'ERROR'}, message)
            return {'CANCELLED'}
        for point, member in points:
            offset = offsets.get(point.as_pointer())
            member.rigid_has_reference = offset is not None
            if offset is not None:
                member.rigid_reference = offset
        settings.rigid_rotation = rotation
        settings.rigid_reference_location = pivot
        settings.rigid_reference_has_location = True
        settings.rigid_reference_driver_location = driver_position
        settings.rigid_reference_driver_rotation = driver_rotation
        settings.rigid_captured_frame = frame
        settings.rigid_captured_subframe = subframe
        settings.rigid_reference_target = settings.rigid_target
        settings.rigid_axis_size = max(.05, max(offset.length for offset in offsets.values()) * .35)
        _rigid_motion.pop(scene.as_pointer(), None)
        settings['rigid_drive_output'] = True
        try:
            sync_timer()
        finally:
            # Range sampling can re-evaluate animation at the current frame.
            # Keep the alignment the user was looking at when they clicked.
            obj.location = location
            setattr(obj, path, local_rotation)
            context.view_layer.update()
        message = f'Set reference pose at frame {frame + subframe:g} from {len(offsets)} points'
        if reused:
            message += f' ({reused} retained from the previous reference)'
        self.report({'INFO'}, message)
        return {'FINISHED'}


def rigid_quality_runs(poses):
    runs = []
    for frame, pose in sorted(poses.items()):
        quality = (5 if pose[5] else pose[2]) if pose else 0
        if runs and runs[-1][1] == frame - 1 and runs[-1][2] == quality:
            runs[-1] = (runs[-1][0], frame, quality)
        else:
            runs.append((frame, frame, quality))
    return tuple(runs)


def collect_rigid_motion(scene, context, body=None, target=None, deltas=None):
    bodies = [body] if body else [item for item in scene.mvt.rigid_bodies if rigid_reference_valid(item)]
    if not bodies:
        return []
    members = {item.as_pointer(): rigid_members(item) for item in bodies}
    points = {point.as_pointer(): point for group in members.values() for point, _ in group}
    start, end = bake_range(scene)
    frame, subframe = scene.frame_current, scene.frame_subframe
    samples = {key: {} for key in members}
    authored = {}
    rotation_mode = target.rotation_mode if target else None
    try:
        # Keep access to anchors outside a custom bake range.
        for current in range(min(scene.frame_start, start), max(scene.frame_end, end) + 1):
            scene.frame_set(current)
            context.view_layer.update()
            graph = context.evaluated_depsgraph_get()
            results = {key: solve_point(scene, point, graph, scan=[]) for key, point in points.items()}
            for item in bodies:
                key = item.as_pointer()
                samples[key][current] = rigid_samples(item, results, members[key])
            if target and start <= current <= end:
                evaluated = target.evaluated_get(graph)
                if evaluated.rotation_mode != rotation_mode:
                    raise ValueError('Use a fixed Rotation Mode over the bake range')
                delta_location, delta_rotation = (deltas[current] if deltas is not None
                                                  else read_rigid_delta(evaluated))
                authored[current] = (evaluated.location.copy(), delta_location,
                                     read_rigid_rotation(evaluated), delta_rotation)
    finally:
        scene.frame_set(frame, subframe=subframe)
        context.view_layer.update()
    motions = _rigid_motion.setdefault(scene.as_pointer(), {})
    for item in bodies:
        key = item.as_pointer()
        poses = prepare_motion(samples[key], Quaternion(item.rigid_rotation),
                               item.rigid_stabilize, item.rigid_fill_gaps)
        motions[key] = RigidMotion(poses, rigid_quality_runs(poses))
    if not target:
        return []
    poses = motions[body.as_pointer()].poses
    return [(current, poses[current], basis) for current, basis in authored.items()]


def write_rigid_bake(settings, obj, samples, start, end, rotation_path):
    motion_paths = {'location', rotation_path}
    paths = motion_paths | RIGID_QUALITY_PATHS
    clear_bake_keys(obj, paths, start, end)
    prior_rotation = prior_euler = None
    for frame, pose, basis in samples:
        obj['mvt_rigid_state'] = pose[2] if pose else 0
        obj['mvt_rigid_estimated'] = pose[5] if pose else 0
        obj['mvt_rigid_rms'] = pose[3] if pose else -1.0
        for path in RIGID_QUALITY_PATHS:
            obj.keyframe_insert(data_path=path, frame=frame, group='MVT Rigid Quality')
        if not pose:
            continue
        base_location, delta_location, base_rotation, delta_rotation = basis
        position, rotation = rigid_motion_delta(settings, pose)
        obj.location = position + rotation @ (base_location + delta_location) - delta_location
        rotation = delta_rotation.inverted() @ rotation @ delta_rotation @ base_rotation
        if prior_rotation is not None and prior_rotation.dot(rotation) < 0:
            rotation.negate()
        prior_rotation = rotation
        prior_euler = assign_rigid_rotation(obj, rotation, rotation_path, prior_euler)
        for path in motion_paths:
            obj.keyframe_insert(data_path=path, frame=frame, group='MVT Rigid Motion')
    set_bake_interpolation(obj, paths, motion_paths, start, end)


def rigid_bake_source(obj, rotation_path):
    animation = obj.animation_data
    source = {
        'rotation_mode': obj.rotation_mode,
        'location': list(obj.location),
        'rotation': list(getattr(obj, rotation_path)),
    }
    if animation and animation.action:
        source['action'] = animation.action
        if HAS_ACTION_SLOTS and animation.action_slot:
            source['slot'] = animation.action_slot.identifier
    return source


def read_rigid_delta(obj):
    if obj.rotation_mode == 'QUATERNION':
        rotation = obj.delta_rotation_quaternion.copy()
    elif obj.rotation_mode == 'AXIS_ANGLE':
        rotation = Quaternion()
    else:
        rotation = obj.delta_rotation_euler.to_quaternion()
    return obj.delta_location.copy(), rotation


def sample_rigid_bake(scene, context, body, obj, source, rotation_path):
    animation = obj.animation_data
    action = animation.action
    slot = animation.action_slot if HAS_ACTION_SLOTS else None
    frame, subframe = scene.frame_current, scene.frame_subframe
    channels = ('location', rotation_path, 'scale', 'delta_location', 'delta_rotation_euler',
                'delta_rotation_quaternion', 'delta_scale')
    original = {channel: tuple(getattr(obj, channel)) for channel in channels}
    deltas = {}
    start, end = bake_range(scene)
    try:
        # Delta keys remain in the current action after the rebake.
        for current in range(start, end + 1):
            scene.frame_set(current)
            context.view_layer.update()
            deltas[current] = read_rigid_delta(obj.evaluated_get(context.evaluated_depsgraph_get()))
        source_action = source.get('action')
        animation.action = source_action
        if HAS_ACTION_SLOTS and source_action and 'slot' in source:
            animation.action_slot = source_action.slots.get(source['slot'])
        obj.location = source['location']
        setattr(obj, rotation_path, source['rotation'])
        return collect_rigid_motion(scene, context, body=body, target=obj, deltas=deltas)
    finally:
        animation.action = action
        if HAS_ACTION_SLOTS:
            animation.action_slot = slot
        for channel, values in original.items():
            setattr(obj, channel, values)
        scene.frame_set(frame, subframe=subframe)
        context.view_layer.update()


def remove_rigid_binding(obj, binding):
    if not binding:
        return
    driver = binding.target
    obj.constraints.remove(binding)
    if driver:
        owners = bpy.data.user_map(subset={driver}).get(driver, ())
        if (driver.users == len(driver.users_collection)
                and all(isinstance(owner, (bpy.types.Collection, bpy.types.Scene)) for owner in owners)):
            remove_managed(driver, RIGID_DRIVER_ROLE)


class MVT_OT_rigid_bake(bpy.types.Operator):
    bl_idname = 'mvt.rigid_bake'
    bl_label = 'Bake Rigid Motion'
    bl_description = 'Bake the final position and rotation directly to the output and remove its live binding'
    bl_options = {'UNDO'}

    def execute(self, context):
        global _busy
        scene = context.scene
        settings = current_rigid_body(scene)
        error = rigid_target_error(scene, settings, baking=True)
        if error or not rigid_reference_valid(settings):
            self.report({'ERROR'}, error or 'Set a reference pose first')
            return {'CANCELLED'}
        obj = settings.rigid_target
        rotation_path = object_rotation_path(obj)
        paths = {'location', rotation_path} | RIGID_QUALITY_PATHS
        animation = obj.animation_data
        source = obj.get('mvt_rigid_bake_source')
        rebake = direct_rigid_bake(obj)
        if rebake and (not source or not animation or source.get('baked_action') != animation.action):
            self.report({'ERROR'}, 'Choose an unbaked action or output to avoid applying rigid motion twice')
            return {'CANCELLED'}
        if rebake and source['rotation_mode'] != obj.rotation_mode:
            self.report({'ERROR'}, 'Restore the Rotation Mode used for the first bake')
            return {'CANCELLED'}
        if animation and (animation.use_tweak_mode or any(not track.mute for track in animation.nla_tracks)
                          or any(curve.data_path in paths for curve in animation.drivers)):
            self.report({'ERROR'}, 'Disable NLA tracks and drivers on the baked channels')
            return {'CANCELLED'}
        if any(curve.lock or curve.mute or curve.modifiers or len(curve.sampled_points)
               for curve in output_curves(obj) if curve.data_path in paths):
            self.report({'ERROR'}, 'Unlock baked channels and remove their modifiers or sampled curves')
            return {'CANCELLED'}
        start, end = bake_range(scene)
        binding = rigid_binding(obj)
        driver = binding.target if binding else None
        if driver and any(key.co.x < start or key.co.x > end
                          for curve in output_curves(driver) for key in curve.keyframe_points):
            self.report({'ERROR'}, 'Include the existing motion helper keys in the bake range before removing it')
            return {'CANCELLED'}
        frame, subframe = scene.frame_current, scene.frame_subframe
        _busy = True
        try:
            sync_inputs(scene)
            if not ensure_rigid_reference_location(scene, context, settings):
                self.report({'ERROR'}, 'Set the reference pose again to recover its pivot')
                return {'CANCELLED'}
            restore_legacy_rigid_base(settings, obj)
            if not rebake:
                source = rigid_bake_source(obj, rotation_path)
            prepare_depths(scene, context)
            try:
                if rebake:
                    samples = sample_rigid_bake(scene, context, settings, obj, source, rotation_path)
                else:
                    samples = collect_rigid_motion(scene, context, body=settings, target=obj)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            count = sum(pose is not None for _, pose, _ in samples)
            if not count:
                self.report({'ERROR'}, 'No usable poses; animation was not changed')
                return {'CANCELLED'}
            if not rebake:
                obj['mvt_rigid_bake_source'] = source
            stored_source = obj['mvt_rigid_bake_source']
            if rebake:
                del stored_source['baked_action']
            # Holding the authored action here makes clear_bake_keys copy it.
            try:
                write_rigid_bake(settings, obj, samples, start, end, rotation_path)
            finally:
                if obj.animation_data and obj.animation_data.action:
                    stored_source['baked_action'] = obj.animation_data.action
            settings.rigid_drive_output = False
            remove_rigid_binding(obj, binding)
        finally:
            try:
                scene.frame_set(frame, subframe=subframe)
            finally:
                _busy = False
        live_handler(scene)
        redraw_editors()
        self.report({'INFO'}, f'Baked {count}/{len(samples)} rigid poses')
        return {'FINISHED'}


class MVT_OT_recreate_output(bpy.types.Operator):
    bl_idname = 'mvt.recreate_output'
    bl_label = 'Create Live Empty'
    bl_description = 'Create a missing output, or resume live updates on the existing output without deleting baked keys'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        point = current_point(context.scene)
        if point is None:
            return {'CANCELLED'}
        if point.output is None:
            point.output = new_empty(context.scene, 'MVT_' + point.name, 'output')
        point.drive_output = True
        sync_timer(prepare=context.scene.mvt.mode == 'POINT')
        return {'FINISHED'}


def group_order(items, preferred="", included=()):
    preferred = preferred.strip().casefold()
    entries = [(index, item.point_group.strip().casefold()) for index, item in enumerate(items)]
    if not included and not any(group for _, group in entries):
        return []
    shared = set(included)
    return bpy.types.UI_UL_list.sort_items_helper(
        entries, key=lambda entry: (entry[1] != preferred or not preferred,
                                    entry[0] not in shared, not bool(entry[1]), entry[1]))


class MVT_UL_rigid_bodies(bpy.types.UIList):
    def filter_items(self, context, data, propname):
        return [], group_order(getattr(data, propname))

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.split(factor=0.55, align=True)
        row.prop(item, 'name', text='', emboss=False, icon='OBJECT_ORIGIN')
        row.prop(item, 'point_group', text='', placeholder='Manual')


class MVT_UL_points(bpy.types.UIList):
    def filter_items(self, context, data, propname):
        scene = context.scene
        body = current_rigid_body(scene) if scene.mvt.mode == 'RIGID' else None
        points = getattr(data, propname)
        if not body or not body.point_group.strip():
            return [], group_order(points)
        shared = {i for i, member in enumerate(body.members) if member.group_use == 'INCLUDE'}
        flags = []
        if body.group_points_only:
            flags = [self.bitflag_filter_item if point_in_group(point, body.point_group) or i in shared else 0
                     for i, point in enumerate(points)]
        return flags, group_order(points, body.point_group, shared)

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        rigid = context.scene.mvt.mode == 'RIGID'
        body = current_rigid_body(context.scene) if rigid else None
        member = body.members[index] if body else None
        shared = (body and body.point_group.strip() and member.group_use == 'INCLUDE'
                  and not point_in_group(item, body.point_group))
        columns = layout.split(factor=RIGID_POINT_COLUMN if rigid else 0.61, align=True)
        row = columns.row(align=True)
        row.prop(item, 'name', text='', emboss=False)
        swatch = row.row(align=True)
        swatch.ui_units_x = 1.1
        swatch.prop(item, 'marker_color', text='')
        if rigid:
            metrics = columns.split(factor=RIGID_WEIGHT_COLUMN, align=True)
            weight = metrics.row(align=True)
            used = rigid_uses_point(body, item, member)
            weight.enabled = used
            weight.prop(member, 'rigid_weight', text='', slider=True)
            preview = current_rigid_preview(context.scene)
            residual = preview.residuals.get(item.as_pointer()) if preview else None
            value = '—'
            if residual:
                distance = '0' if residual.distance < 1e-6 else f'{residual.distance:.3g}'
                value = '~' + distance if residual.estimated else distance
            trailing = metrics.row(align=True)
            trailing.label(text=value)
            icon = 'LINKED' if shared else ('HIDE_OFF' if used else 'HIDE_ON')
            if body.point_group.strip():
                trailing.operator('mvt.rigid_point_toggle', text='', icon=icon, emboss=False).index = index
            else:
                trailing.prop(member, 'rigid_use', text='', icon=icon, emboss=False)
        else:
            group = columns.row(align=True)
            group.prop(item, 'point_group', text='', placeholder='No Group')
            group.prop(item, 'visible', text='', icon='HIDE_OFF' if item.visible else 'HIDE_ON', emboss=False)


class MVT_OT_range(bpy.types.Operator):
    bl_idname = 'mvt.range'
    bl_label = 'Set Bake Range'
    bl_options = {'UNDO'}
    action: EnumProperty(items=[('IN', 'Set In', 'Set In to the current frame'),
                                ('OUT', 'Set Out', 'Set Out to the current frame'),
                                ('PREVIEW', 'Toggle Preview Range', "Toggle Blender's preview range and sync it to In and Out")])

    def execute(self, context):
        scene = context.scene
        if self.action == 'IN':
            scene.mvt.frame_start = scene.frame_current
        elif self.action == 'OUT':
            scene.mvt.frame_end = scene.frame_current
        else:
            if not scene.mvt.use_custom_range:
                return {'CANCELLED'}
            scene.use_preview_range = not scene.use_preview_range
            sync_preview_range(scene)
        return {'FINISHED'}


def draw_bake_range(layout, scene):
    settings = scene.mvt
    row = layout.row(align=True)
    row.prop(settings, 'use_custom_range')
    if settings.use_custom_range:
        row.operator('mvt.range', text='', icon='PREVIEW_RANGE',
                     depress=scene.use_preview_range).action = 'PREVIEW'
        row = layout.row(align=True)
        row.operator('mvt.range', text='', icon='TRIA_LEFT_BAR').action = 'IN'
        row.prop(settings, 'frame_start', text='In')
        row.prop(settings, 'frame_end', text='Out')
        row.operator('mvt.range', text='', icon='TRIA_RIGHT_BAR').action = 'OUT'
    else:
        start, end = bake_range(scene)
        layout.label(text=f'Scene range: {start}–{end}')


def draw_rigid_panel(layout, scene, body):
    settings = body
    block = layout.box()
    block.label(text='Rigid Body', icon='OBJECT_ORIGIN')
    row = block.row(align=True)
    row.prop(settings, 'rigid_target')
    if settings.rigid_target is None:
        row.operator('mvt.rigid_add_output', text='', icon='ADD')
    valid = rigid_reference_valid(settings)
    reference = block.column(align=True)
    reference.operator('mvt.rigid_capture', icon='TRACKING_BACKWARDS')
    if valid:
        frame = settings.rigid_captured_frame + settings.rigid_captured_subframe
        reference.label(text=f'Reference Frame: {frame:g}')
    motion = block.column(align=True)
    motion.prop(settings, 'rigid_stabilize')
    motion.prop(settings, 'rigid_fill_gaps')
    motion.prop(settings, 'rigid_estimate_weight', slider=True)
    if not valid:
        block.label(text='Set a reference pose first', icon='INFO')
    else:
        draw_rigid_status(block, scene, body)
    bake = layout.box()
    bake.label(text='Bake', icon='ACTION')
    draw_bake_range(bake, scene)
    row = bake.row()
    row.enabled = valid
    row.scale_y = 1.3
    row.operator('mvt.rigid_bake', text='Bake Active Rigid Body', icon='ACTION')


def draw_rigid_status(layout, scene, body):
    settings = scene.mvt
    status = layout.column(align=True)
    status.label(text=f'{len(rigid_members(body))} calibrated points enabled')
    member = body.members[settings.active_point]
    if rigid_uses_point(body, settings.points[settings.active_point], member) and not member.rigid_has_reference:
        status.label(text='Active point needs reference capture', icon='ERROR')

    preview = current_rigid_preview(scene)
    summary, icon = 'Preview needs an update', 'INFO'
    details, detail_icon = '', 'NONE'
    if preview:
        pose, drive_error = preview.pose, preview.drive_error
        if pose:
            _, _, state, rms, count, estimated = pose
            label = ('', 'Position only', 'Axis + estimated roll', 'Full pose', 'Filled gap')[state]
            summary, icon = f'{label}  |  {count} points', 'CHECKMARK'
            if state != 4:
                details = f'RMS {rms:.5g}  |  {estimated} estimated'
        else:
            summary, icon = 'No usable observations at this frame', 'ERROR'
    else:
        drive_error = None

    if drive_error:
        details, detail_icon = drive_error, 'ERROR'
    elif ((body.rigid_stabilize or body.rigid_fill_gaps or settings.show_rigid_quality)
          and body.as_pointer() not in _rigid_motion.get(scene.as_pointer(), {})):
        details = 'Manual Update prepares rigid motion'
        detail_icon = 'INFO'

    # Keep both rows while the solver's preview is invalidated and refreshed.
    status.label(text=summary, icon=icon)
    status.label(text=details, icon=detail_icon)


def draw_options(layout, settings, point):
    options = layout.column(align=True)
    options.prop(settings, 'show_advanced', emboss=False,
                  icon='TRIA_DOWN' if settings.show_advanced else 'TRIA_RIGHT')
    if settings.show_advanced:
        options.prop(point, 'min_angle', text='Min Angle (°)')
        options.prop(point, 'max_error', text='Max Ray RMS')
        options.prop(settings, 'marker_shape')
        options.prop(settings, 'marker_size')
        options.separator()
        options.prop(settings, 'ray_style')
        options.prop(settings, 'ray_width')
        options.prop(settings, 'ray_opacity')
        if settings.mode == 'RIGID':
            options.separator()
            options.prop(settings, 'rigid_axis_scale')
            options.prop(settings, 'rigid_axis_width')


def draw_panel(self, context):
    layout = self.layout
    settings = context.scene.mvt
    rigid = settings.mode == 'RIGID'
    layout.row(align=True).prop(settings, 'mode', expand=True)
    body = current_rigid_body(context.scene) if rigid else None
    if rigid:
        bodies = layout.row()
        bodies.template_list('MVT_UL_rigid_bodies', '', settings, 'rigid_bodies', settings,
                             'active_rigid_body', rows=2)
        controls = bodies.column(align=True)
        controls.operator('mvt.rigid_body_add', text='', icon='ADD')
        controls.operator('mvt.rigid_body_remove', text='', icon='REMOVE')
        if body is None:
            return
    row = layout.row()
    point_list = row.column(align=True)
    if rigid and settings.points:
        headings = point_list.split(factor=RIGID_POINT_COLUMN, align=True)
        headings.label(text='Point')
        labels = headings.split(factor=RIGID_WEIGHT_COLUMN, align=True)
        weight = labels.row()
        weight.alignment = 'CENTER'
        weight.label(text='Weight')
        labels.label(text='Residual')
    point_list.template_list('MVT_UL_points', '', settings, 'points', settings, 'active_point', rows=3)
    if rigid and body.point_group.strip():
        row.column(align=True).prop(body, 'group_points_only', text='', icon='FILTER', toggle=True)
    if not rigid:
        col = row.column(align=True)
        col.operator('mvt.point_add', text='', icon='ADD')
        if current_point(context.scene):
            col.operator('mvt.point_add', text='', icon='DUPLICATE').copy_views = True
        col.operator('mvt.point_remove', text='', icon='REMOVE')
    point = current_point(context.scene)
    if not point:
        layout.label(text=('Set up observations in Point mode.' if rigid
                           else 'Add a point, then assign two or more views.'))
        return
    updates = layout.box()
    header = updates.row(align=True)
    header.alignment = 'LEFT'
    header.prop(settings, 'auto_update')
    header.operator('mvt.update', text='', icon='FILE_REFRESH')
    preview_current = (current_rigid_preview(context.scene) is not None if rigid else
                       _preview_frames.get(point.as_pointer()) == context.scene.frame_current_final)
    if rigid and not settings.auto_update:
        warning = updates.row()
        warning.alert = not preview_current
        if preview_current:
            warning.label(text='Preview is current', icon='CHECKMARK')
        else:
            warning.label(text='Enable Live Updates or update manually', icon='ERROR')
    elif not settings.auto_update and not preview_current:
        warning = updates.column(align=True)
        warning.alert = True
        warning.label(text='Preview needs an update', icon='ERROR')
        warning.label(text='Enable Live Updates')
        warning.label(text='or click Manual Update')
    if not rigid:
        drive = updates.row()
        drive.enabled = settings.auto_update and point.output is not None
        drive.prop(point, 'drive_output')
    else:
        drive = updates.row()
        drive.enabled = settings.auto_update and (rigid_reference_valid(body) or body.rigid_drive_output)
        drive.prop(body, 'rigid_drive_output')

    overlays = layout.box()
    header = overlays.row(align=True)
    header.alignment = 'LEFT'
    header.label(text='Overlays', icon='OVERLAY')
    header.prop(settings, 'show_overlays', text='', toggle=True,
                icon='RESTRICT_VIEW_OFF' if settings.show_overlays else 'RESTRICT_VIEW_ON')
    options = overlays.column(align=True)
    options.enabled = settings.show_overlays
    row = options.split(factor=0.5)
    row.prop(settings, 'show_rigid_points' if rigid else 'show_point_markers')
    row.prop(settings, 'tracker_overlay')
    if rigid:
        row = options.split(factor=0.5)
        row.prop(settings, 'show_rigid_axes')
        row.prop(settings, 'show_rigid_quality')
    else:
        options.prop(settings, 'show_quality')
    if rigid:
        draw_rigid_panel(layout, context.scene, body)
        draw_options(layout, settings, point)
        return

    row = layout.row(align=True)
    row.prop(point, 'output')
    row.operator('mvt.recreate_output', text='', icon='ADD')
    main_camera = layout.split(factor=0.33, align=True)
    main_camera.label(text='Main Camera')
    main_camera.prop(point, 'main_camera', text='', placeholder='Weighted Views')
    layout.prop(point, 'missing_mode')
    status = _status.get(point.as_pointer())
    if preview_current and status:
        layout.label(text=status[0], icon='CHECKMARK' if status[2] else 'ERROR')
    layout.separator()
    header = layout.row(align=True)
    header.alignment = 'LEFT'
    header.label(text='Views', icon='CAMERA_DATA')
    toggle = header.row(align=True)
    toggle.enabled = bool(len(point.observations))
    all_expanded = all(obs.expanded for obs in point.observations)
    toggle.operator('mvt.expand_views', text='', icon='TRIA_DOWN' if all_expanded else 'TRIA_RIGHT')
    for index, obs in enumerate(point.observations):
        box = layout.box()
        row = box.row(align=True)
        row.prop(obs, 'expanded', text='', emboss=False,
                 icon='TRIA_DOWN' if obs.expanded else 'TRIA_RIGHT')
        row.prop(obs, 'enabled', text='')
        row.prop(obs, 'name', text='')
        swatch = row.row(align=True)
        swatch.ui_units_x = 1.5
        swatch.prop(obs, 'view_color', text='')
        op = row.operator('mvt.observation', text='', icon='X')
        op.remove, op.index = True, index
        if not obs.expanded:
            continue
        box.prop(obs, 'mode', expand=True)
        box.prop(obs, 'camera')
        if obs.mode == 'TRACK':
            box.prop(obs, 'clip')
            if obs.clip:
                box.prop_search(obs, 'tracking_object', obs.clip.tracking, 'objects')
                tracking_obj = obs.clip.tracking.objects.get(obs.tracking_object)
                if tracking_obj:
                    box.prop_search(obs, 'track', tracking_obj, 'tracks')
            else:
                box.prop(obs, 'track')
            track_options = box.split(factor=0.5)
            track_options.row().prop(obs, 'undistort')
            color_option = track_options.row()
            color_option.enabled = editable_observation_track(obs) is not None
            color_option.prop(obs, 'write_track_color')
        else:
            box.prop(obs, 'source')
        box.prop(obs, 'weight')
        if (status and index < len(status[1])
                and status[3] == context.scene.frame_current_final):
            box.label(text=status[1][index])
    layout.operator('mvt.observation', text='Add View', icon='ADD')
    layout.separator()
    bake = layout.box()
    bake.label(text='Bake', icon='ACTION')
    draw_bake_range(bake, context.scene)
    primary = bake.row()
    primary.scale_y = 1.3
    primary.operator('mvt.bake', text='Bake Visible All', icon='ACTION').scope = 'VISIBLE'
    bake.operator('mvt.bake', icon='EMPTY_AXIS')

    draw_options(layout, settings, point)


class MVT_PT_view(bpy.types.Panel):
    bl_label = 'Witness Solver'
    bl_idname = 'MVT_PT_view'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Witness'
    draw = draw_panel


class MVT_PT_clip(bpy.types.Panel):
    bl_label = 'Witness Solver'
    bl_idname = 'MVT_PT_clip'
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Witness'
    draw = draw_panel


classes = (MVT_DepthSample, MVT_QualityRun, MVT_Observation, MVT_Point, MVT_RigidMember, MVT_RigidBody, MVT_Settings, MVT_OT_point_add,
           MVT_OT_point_remove, MVT_OT_observation, MVT_OT_expand_views, MVT_OT_update, MVT_OT_bake,
           MVT_OT_rigid_body_add, MVT_OT_rigid_body_remove, MVT_OT_rigid_point_toggle, MVT_OT_rigid_add_output,
           MVT_OT_rigid_capture, MVT_OT_rigid_bake, MVT_OT_recreate_output, MVT_OT_range,
           MVT_UL_rigid_bodies, MVT_UL_points, MVT_PT_view, MVT_PT_clip)


def register():
    global _timeline_handler, _viewport_handler, _marker_handler
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mvt = PointerProperty(type=MVT_Settings)
    depth.register()
    bpy.app.handlers.load_post.append(load_handler)
    bpy.app.handlers.undo_post.append(clear_analysis_caches)
    bpy.app.handlers.redo_post.append(clear_analysis_caches)
    subscribe_preview_range()
    bpy.app.timers.register(initialize_auto_update, first_interval=0)
    if not bpy.app.background:
        _timeline_handler = bpy.types.SpaceDopeSheetEditor.draw_handler_add(
            draw_timeline_quality, (), 'WINDOW', 'POST_PIXEL')
        _viewport_handler = bpy.types.SpaceView3D.draw_handler_add(
            draw_viewport, (), 'WINDOW', 'POST_VIEW')
        _marker_handler = bpy.types.SpaceView3D.draw_handler_add(
            draw_markers, (), 'WINDOW', 'POST_PIXEL')
        redraw_editors()


def unregister():
    global _timeline_handler, _viewport_handler, _marker_handler
    if _timeline_handler is not None:
        bpy.types.SpaceDopeSheetEditor.draw_handler_remove(_timeline_handler, 'WINDOW')
        _timeline_handler = None
    if _viewport_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_viewport_handler, 'WINDOW')
        _viewport_handler = None
    if _marker_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_marker_handler, 'WINDOW')
        _marker_handler = None
    redraw_editors()
    for callback in (initialize_auto_update, refresh_settings, refresh_frame):
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
    bpy.msgbus.clear_by_owner(_range_subscription)
    for handlers, callback in ((bpy.app.handlers.frame_change_post, queue_frame_refresh),
                               (bpy.app.handlers.load_post, load_handler),
                               (bpy.app.handlers.undo_post, clear_analysis_caches),
                               (bpy.app.handlers.redo_post, clear_analysis_caches)):
        if callback in handlers:
            handlers.remove(callback)
    depth.unregister()
    del bpy.types.Scene.mvt
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    _status.clear()
    _preview.clear()
    _preview_frames.clear()
    _depth_curves.clear()
    _rigid_preview.clear()
    _rigid_motion.clear()
