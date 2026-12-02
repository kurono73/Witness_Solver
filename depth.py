"""Interactive depth adjustment on a camera-to-object ray."""
from math import cos, exp, pi, sin
from typing import NamedTuple

import blf
import bpy
import gpu
from bpy.app.handlers import persistent
from bpy_extras.view3d_utils import location_3d_to_region_2d
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector


class Ray(NamedTuple):
    origin: Vector
    direction: Vector
    forward: Vector


class DepthMode(NamedTuple):
    workspace: bpy.types.WorkSpace
    previous_tool: str | None
    gizmos: dict


_active = None
_depth_modes = {}
_depth_mode_subscription = object()
SELECTION_TOOL = 'builtin.select_box'
OBJECT_GIZMOS = ('show_gizmo_object_translate', 'show_gizmo_object_rotate', 'show_gizmo_object_scale')
_keymap = None
_keymap_item = None


def object_tool(workspace):
    tool = workspace.tools.from_space_view3d_mode('OBJECT', create=False)
    return tool.idname if tool else None


def suppress_object_gizmos(mode, screen):
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        space = area.spaces.active
        key = space.as_pointer()
        if key not in mode.gizmos:
            mode.gizmos[key] = (space, tuple(getattr(space, name) for name in OBJECT_GIZMOS))
        for name in OBJECT_GIZMOS:
            if getattr(space, name):
                setattr(space, name, False)
        area.tag_redraw()


def restore_object_gizmos(mode):
    for space, values in mode.gizmos.values():
        try:
            for name, value in zip(OBJECT_GIZMOS, values):
                if getattr(space, name) != value:
                    setattr(space, name, value)
        except ReferenceError:
            # The user closed this viewport while editing depth.
            continue


@persistent
def restore_gizmos_for_save(_):
    for mode in _depth_modes.values():
        restore_object_gizmos(mode)


@persistent
def resume_gizmos_after_save(_):
    if _depth_modes:
        sync_depth_modes()


def stop_depth_mode(mode):
    restore_object_gizmos(mode)
    _depth_modes.pop(mode.workspace.as_pointer(), None)
    if not _depth_modes:
        bpy.msgbus.clear_by_owner(_depth_mode_subscription)


def sync_depth_modes():
    for mode in tuple(_depth_modes.values()):
        if object_tool(mode.workspace) != SELECTION_TOOL:
            stop_depth_mode(mode)
    for window in bpy.context.window_manager.windows:
        mode = _depth_modes.get(window.workspace.as_pointer())
        if mode:
            suppress_object_gizmos(mode, window.screen)
    return None


def depth_enabled(context):
    if context.workspace is None or context.mode != 'OBJECT':
        return False
    if context.workspace.as_pointer() not in _depth_modes:
        return False
    enabled = object_tool(context.workspace) == SELECTION_TOOL
    space = context.space_data
    if not enabled or (isinstance(space, bpy.types.SpaceView3D)
                       and any(getattr(space, name) for name in OBJECT_GIZMOS)):
        if not bpy.app.timers.is_registered(sync_depth_modes):
            bpy.app.timers.register(sync_depth_modes, first_interval=0)
    return enabled


def exit_depth(context):
    mode = _depth_modes.get(context.workspace.as_pointer())
    if not mode:
        return
    stop_depth_mode(mode)
    previous = mode.previous_tool
    if (context.mode == 'OBJECT' and object_tool(context.workspace) == SELECTION_TOOL
            and previous and previous not in {SELECTION_TOOL, 'mvt.ray_depth'}):
        bpy.ops.wm.tool_set_by_id(name=previous)


@persistent
def close_depth_modes(_=None):
    if not _depth_modes and not bpy.app.timers.is_registered(sync_depth_modes):
        return
    for window in bpy.context.window_manager.windows:
        if window.workspace.as_pointer() in _depth_modes:
            area = next((area for area in window.screen.areas if area.type == 'VIEW_3D'), None)
            if area is not None:
                with bpy.context.temp_override(window=window, area=area):
                    exit_depth(bpy.context)
    for mode in tuple(_depth_modes.values()):
        stop_depth_mode(mode)
    if bpy.app.timers.is_registered(sync_depth_modes):
        bpy.app.timers.unregister(sync_depth_modes)


class MVT_DepthSettings(bpy.types.PropertyGroup):
    keep_size: BoolProperty(name="Keep Screen Size",
                            description="Scale with perspective depth to preserve the size seen by the camera")
    insert_key: BoolProperty(name="Insert Keyframe",
                             description="On confirmation, key Location, current Rotation, and Scale when adjusted")
    pinned: BoolProperty()
    pinned_camera_only: BoolProperty()
    pinned_camera_name: StringProperty()
    pinned_frame: FloatProperty()
    pinned_origin: FloatVectorProperty(size=3)
    pinned_direction: FloatVectorProperty(size=3)
    pinned_forward: FloatVectorProperty(size=3)


def depth_target(context):
    obj = context.active_object
    if obj is None or not obj.select_get():
        return None
    if obj != context.scene.camera:
        return obj
    targets = [other for other in context.selected_objects if other != obj and other.is_editable]
    return targets[0] if len(targets) == 1 else None


def camera_frame(scene, graph):
    camera = scene.camera
    if not camera or camera.name not in scene.objects:
        raise ValueError('Set the active camera for this scene')
    camera = camera.evaluated_get(graph)
    if camera.data.type != 'PERSP':
        raise ValueError('Choose a perspective camera')
    origin = camera.matrix_world.translation.copy()
    forward = camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    return origin, forward


def ray_through_target(obj, graph, origin, forward):
    offset = obj.evaluated_get(graph).matrix_world.translation - origin
    if offset.dot(forward) <= 1e-6:
        raise ValueError('The object origin must be in front of the camera')
    return Ray(origin, offset.normalized(), forward)


def current_ray(context, obj):
    if obj == context.scene.camera:
        raise ValueError('Select a target other than the active camera')
    graph = context.evaluated_depsgraph_get()
    return ray_through_target(obj, graph, *camera_frame(context.scene, graph))


def working_ray(context, obj):
    settings = context.scene.mvt_depth
    if not settings.pinned:
        return current_ray(context, obj)
    origin = Vector(settings.pinned_origin)
    forward = Vector(settings.pinned_forward)
    if settings.pinned_camera_only:
        return ray_through_target(obj, context.evaluated_depsgraph_get(), origin, forward)
    return Ray(origin, Vector(settings.pinned_direction), forward)


def screen_direction(context, point, direction, distance):
    region, view = context.region, context.region_data
    start = location_3d_to_region_2d(region, view, point)
    end = location_3d_to_region_2d(region, view, point + direction * distance)
    if start is not None and end is not None and (end - start).length > 6:
        return (end - start).normalized()
    return Vector((1, 0))


def target_error(context, obj, keep_size):
    if context.mode != 'OBJECT' or not obj or not obj.select_get() or not obj.is_editable:
        return 'Select an editable target in Object Mode'
    camera = context.scene.camera
    while camera:
        if camera == obj:
            return 'Choose a target that does not move the ray camera'
        camera = camera.parent
    if any(not c.mute and c.influence > 0 for c in obj.constraints):
        return 'Bake or disable the active constraints first'
    if any(obj.lock_location) or (keep_size and any(obj.lock_scale)):
        return 'Unlock the Location and required Scale channels'
    animation = obj.animation_data
    paths = {'location', 'scale'} if keep_size else {'location'}
    if animation and (animation.use_tweak_mode
                      or (animation.use_nla and any(not track.mute for track in animation.nla_tracks))
                      or any(curve.data_path in paths for curve in animation.drivers)):
        return 'Bake or disable NLA and drivers affecting the target first'
    settings = context.scene.mvt
    if settings.auto_update and ((settings.mode == 'POINT'
            and any(point.output == obj and point.drive_output for point in settings.points))
            or (settings.mode == 'RIGID' and any(body.rigid_target == obj and body.rigid_drive_output
                                                for body in settings.rigid_bodies))):
        return 'Disable live output driving or bake the target first'
    return None


class DepthDrag:
    def __init__(self, context, obj, ray, keep_size):
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        self.object = obj
        self.ray = ray
        self.keep_size = keep_size
        self.location = obj.location.copy()
        self.scale = obj.scale.copy()
        self.world = evaluated.matrix_world.translation.copy()
        try:
            self.to_local = (evaluated.matrix_basis.to_3x3()
                             @ evaluated.matrix_world.to_3x3().inverted())
        except ValueError as exc:
            raise ValueError('Use a target with nonzero world scale') from exc
        offset = self.world - ray.origin
        self.depth = offset.dot(ray.direction)
        self.screen_depth = offset.dot(ray.forward)
        if self.depth <= 1e-6 or (keep_size and self.screen_depth <= 1e-6):
            raise ValueError('The object must be in front of the ray origin')

    def apply(self, factor):
        self.point = self.ray.origin + self.ray.direction * (self.depth * factor)
        self.object.location = self.location + self.to_local @ (self.point - self.world)
        if self.keep_size:
            depth = (self.point - self.ray.origin).dot(self.ray.forward)
            self.object.scale = self.scale * (depth / self.screen_depth)

    def restore(self):
        self.object.location = self.location
        if self.keep_size:
            self.object.scale = self.scale


def key_result(context, drag):
    from . import object_rotation_path, output_curves

    scene = context.scene
    auto = scene.tool_settings
    insert_rotation = scene.mvt_depth.insert_key
    insert = insert_rotation or (auto.use_keyframe_insert_auto and auto.auto_keying_mode != 'REPLACE_KEYS')
    frame = scene.frame_current + scene.frame_subframe
    obj = drag.object
    paths = []
    if (obj.location - drag.location).length_squared > 1e-16:
        paths.append('location')
    if drag.keep_size and (obj.scale - drag.scale).length_squared > 1e-16:
        paths.append('scale')
    if not paths:
        return None
    curves = [curve for curve in output_curves(obj) if curve.data_path in paths]
    existing = [(curve.data_path, curve.array_index) for curve in curves
                if any(abs(key.co.x - frame) < 1e-4 for key in curve.keyframe_points)]
    animation = obj.animation_data
    driven_rotation = set()
    if (insert or existing) and animation and animation.action:
        if animation.action.users > 1 or animation.action.library:
            animation.action = animation.action.copy()
    if insert:
        keyed = [obj.keyframe_insert(data_path=path, frame=frame) for path in paths]
        if insert_rotation:
            rotation_path = object_rotation_path(obj)
            if animation:
                driven_rotation = {curve.array_index for curve in animation.drivers
                                   if curve.data_path == rotation_path}
            keyed.extend(obj.keyframe_insert(data_path=rotation_path, index=index, frame=frame)
                         for index in range(len(getattr(obj, rotation_path))) if index not in driven_rotation)
    else:
        keyed = [obj.keyframe_insert(data_path=path, index=index, frame=frame,
                                    options={'INSERTKEY_REPLACE'}) for path, index in existing]
    if not all(keyed):
        return 'Some transform channels could not be keyed'
    if driven_rotation:
        return 'Rotation channels controlled by drivers were skipped'
    if not insert and len(existing) < len(curves):
        return 'Enable Insert Keyframe to retain all changes on animated channels'
    return None


class MVT_OT_depth_pin(bpy.types.Operator):
    bl_idname = 'mvt.depth_pin'
    bl_label = 'Lock to Frame'
    bl_description = 'Freeze the ray at this frame, or lock just the camera when no target is selected'
    bl_options = {'UNDO'}

    def execute(self, context):
        settings = context.scene.mvt_depth
        if settings.pinned:
            settings.pinned = False
            settings.pinned_camera_only = False
            settings.pinned_camera_name = ''
            return {'FINISHED'}
        obj = depth_target(context)
        graph = context.evaluated_depsgraph_get()
        try:
            origin, forward = camera_frame(context.scene, graph)
            direction = ray_through_target(obj, graph, origin, forward).direction if obj else (0, 0, 0)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        settings.pinned_origin, settings.pinned_direction, settings.pinned_forward = origin, direction, forward
        settings.pinned_frame = context.scene.frame_current + context.scene.frame_subframe
        settings.pinned_camera_only = obj is None
        settings.pinned_camera_name = context.scene.camera.name
        settings.pinned = True
        return {'FINISHED'}


class MVT_OT_depth_mode(bpy.types.Operator):
    bl_idname = 'view3d.mvt_depth_mode'
    bl_label = 'Edit Depth Along Ray'
    bl_description = ('Toggle editing the active object\'s depth along the camera-to-object ray. '
                      'When enabled, move with G or the ray gizmo')

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D' and context.mode == 'OBJECT'

    def execute(self, context):
        workspace = context.workspace
        if depth_enabled(context):
            exit_depth(context)
            result = {'FINISHED'}
        else:
            previous = object_tool(workspace)
            # Selection has no transform widget that could bypass the ray.
            result = ({'FINISHED'} if previous == SELECTION_TOOL
                      else bpy.ops.wm.tool_set_by_id(name=SELECTION_TOOL))
            if 'FINISHED' in result:
                if not _depth_modes:
                    bpy.msgbus.subscribe_rna(key=(bpy.types.WorkSpace, 'tools'), owner=_depth_mode_subscription,
                                             args=(), notify=sync_depth_modes)
                _depth_modes[workspace.as_pointer()] = DepthMode(workspace, previous, {})
                sync_depth_modes()
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return result


class MVT_OT_depth_adjust(bpy.types.Operator):
    bl_idname = 'mvt.depth_adjust'
    bl_label = 'Move Along Ray'
    bl_description = 'Move along the camera ray. Hold Shift for fine adjustment'
    bl_options = {'UNDO', 'BLOCKING', 'INTERNAL'}

    from_gizmo: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'VIEW_3D'
                and context.region_data is not None and depth_enabled(context))

    def invoke(self, context, event):
        global _active
        if _active is not None:
            return {'CANCELLED'}
        settings = context.scene.mvt_depth
        obj = depth_target(context)
        error = target_error(context, obj, settings.keep_size)
        if error:
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        try:
            ray = working_ray(context, obj)
            self.drag = DepthDrag(context, obj, ray, settings.keep_size)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.scene = context.scene
        self.frame = (self.scene.frame_current, self.scene.frame_subframe)
        self.area = context.area
        self.workspace = context.workspace
        self.mouse = Vector((event.mouse_x, event.mouse_y))
        self.log_factor = 0.0
        self.drag.apply(1.0)
        self.motion_direction = screen_direction(context, self.drag.point, ray.direction, self.drag.depth * .2)
        _active = self
        confirmation = 'Release or Enter' if self.from_gizmo else 'Click or Enter'
        self.workspace.status_text_set(
            f'Move along ray   Shift: Fine   {confirmation}: Confirm   Esc: Cancel')
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def close(self):
        global _active
        _active = None
        self.workspace.status_text_set(None)
        if self.area:
            self.area.tag_redraw()

    def cancel(self, context):
        if _active is self:
            try:
                frame, subframe = self.scene.frame_current, self.scene.frame_subframe
                self.drag.restore()
                if self.frame != (frame, subframe):
                    self.scene.frame_set(frame, subframe=subframe)
            except ReferenceError:
                pass
            finally:
                self.close()

    def modal(self, context, event):
        if _active is not self:
            return {'CANCELLED'}
        if context.scene != self.scene or self.frame != (self.scene.frame_current, self.scene.frame_subframe):
            self.cancel(context)
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.cancel(context)
            return {'CANCELLED'}
        confirm = ((event.type == 'LEFTMOUSE' and event.value == ('RELEASE' if self.from_gizmo else 'PRESS'))
                   or (event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS'))
        if confirm:
            try:
                warning = key_result(context, self.drag)
            finally:
                self.close()
            if warning:
                self.report({'WARNING'}, warning)
            return {'FINISHED'}
        if event.type == 'MOUSEMOVE':
            step = .001 if event.shift else .01
            mouse = Vector((event.mouse_x, event.mouse_y))
            offset = (mouse - self.mouse).dot(self.motion_direction)
            self.log_factor = max(-12, min(12, self.log_factor + offset * step))
            self.mouse = mouse
            self.drag.apply(exp(self.log_factor))
            self.area.tag_redraw()
        return {'RUNNING_MODAL'}


def preview_ray(context):
    if _active is not None and context.area == _active.area:
        drag = _active.drag
        return drag.ray, drag.point
    obj = depth_target(context)
    if obj:
        try:
            return working_ray(context, obj), obj.matrix_world.translation
        except ValueError:
            return None
    return None


def draw_ray(context):
    if not depth_enabled(context):
        return
    preview = preview_ray(context)
    if preview is None:
        return
    ray, point = preview
    length = (point - ray.origin).length * 1.5
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('color', (1.0, .66, .20, 1.0))
    batch_for_shader(shader, 'LINES',
                     {'pos': (ray.origin, ray.origin + ray.direction * length)}).draw(shader)


class MVT_GGT_depth(bpy.types.GizmoGroup):
    bl_idname = 'MVT_GGT_depth'
    bl_label = 'Ray Depth Handle'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        return depth_enabled(context)

    def setup(self, context):
        arrow = self.gizmos.new('GIZMO_GT_arrow_3d')
        arrow.target_set_operator('mvt.depth_adjust').from_gizmo = True
        # The operator applies the movement; the native arrow adds its own offset by default.
        arrow.target_set_handler('offset', get=lambda: 0.0, set=lambda _value: None)
        arrow.alpha = .85
        arrow.alpha_highlight = 1.0
        arrow.line_width = 2.0
        arrow.scale_basis = 1.0
        self.arrow = arrow

    def draw_prepare(self, context):
        preview = preview_ray(context)
        if preview is None:
            self.arrow.hide = True
            return
        ray, point = preview
        color = context.preferences.themes[0].user_interface.axis_z
        self.arrow.color = self.arrow.color_highlight = color
        basis = ray.direction.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        basis.translation = point
        self.arrow.matrix_basis = basis
        self.arrow.hide = False


class MVT_GT_depth_exit(bpy.types.Gizmo):
    bl_idname = 'MVT_GT_depth_exit'
    __slots__ = ('shape',)
    label = '×  Exit Ray Depth'
    width = 122
    height = 25

    @classmethod
    def bounds(cls, context):
        scale = context.preferences.system.ui_scale
        width, height = cls.width * scale, cls.height * scale
        x = (context.region.width - width) / 2
        # The tool header can overlap the window region.
        y = context.region.height - height - 46 * scale
        return x, y, width, height

    def setup(self):
        radius_x, radius_y = 5 / self.width, 5 / self.height
        centers = ((1 - radius_x, 1 - radius_y), (radius_x, 1 - radius_y),
                   (radius_x, radius_y), (1 - radius_x, radius_y))
        outline = []
        for corner, (x, y) in enumerate(centers):
            for step in range(5):
                angle = (corner + step / 4) * pi / 2
                outline.append((x + cos(angle) * radius_x, y + sin(angle) * radius_y))
        self.shape = self.new_custom_shape('TRIS', [
            (*point, 0) for a, b in zip(outline, outline[1:] + outline[:1])
            for point in ((.5, .5), a, b)
        ])

    def draw(self, context):
        x, y, width, height = self.bounds(context)
        matrix = Matrix.Diagonal((width, height, 1, 1))
        matrix.translation = (x, y, 0)
        self.draw_custom_shape(self.shape, matrix=matrix)

        font = 0
        blf.size(font, round(12 * context.preferences.system.ui_scale))
        label_width, label_height = blf.dimensions(font, self.label)
        blf.color(font, .85, .85, .85, 1)
        blf.position(font, x + (width - label_width) / 2, y + (height - label_height) / 2, 0)
        blf.draw(font, self.label)

    def test_select(self, context, location):
        x, y, width, height = self.bounds(context)
        return 0 if x <= location[0] < x + width and y <= location[1] < y + height else -1


class MVT_GGT_depth_exit(bpy.types.GizmoGroup):
    bl_idname = 'MVT_GGT_depth_exit'
    bl_label = 'Exit Ray Depth'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        return depth_enabled(context)

    def setup(self, context):
        button = self.gizmos.new(MVT_GT_depth_exit.bl_idname)
        button.target_set_operator('view3d.mvt_depth_mode')
        button.color = (.13, .13, .13)
        button.color_highlight = (.23, .23, .23)
        button.alpha = .9
        button.alpha_highlight = 1


class MVT_PT_depth(bpy.types.Panel):
    bl_idname = 'MVT_PT_depth'
    bl_label = 'Ray Depth'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Witness'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        scene = context.scene
        settings = scene.mvt_depth
        layout = self.layout
        row = layout.row(align=True)
        row.prop(scene, 'camera', icon='OUTLINER_OB_CAMERA')
        row.operator('mvt.depth_pin', text='', icon='LOCKED' if settings.pinned else 'UNLOCKED',
                     depress=settings.pinned)
        if context.mode == 'OBJECT' and scene.camera and context.active_object == scene.camera:
            obj = depth_target(context)
            if obj:
                layout.label(text=f'Target: {obj.name}', icon='OBJECT_DATA')
            elif settings.pinned:
                layout.label(text='Select the object to adjust', icon='INFO')

        layout.separator(factor=0.5)
        action = layout.row()
        action.scale_y = 1.45
        enabled = depth_enabled(context)
        action.enabled = context.mode == 'OBJECT'
        if enabled:
            action.operator('view3d.mvt_depth_mode', text='Exit Ray Depth', icon='X', depress=True)
            layout.label(text='G or drag the depth gizmo')
        else:
            action.operator('view3d.mvt_depth_mode', icon='EMPTY_AXIS')

        layout.separator(factor=0.5)
        options = layout.column(align=True)
        options.prop(settings, 'keep_size')
        options.prop(settings, 'insert_key')
        if settings.pinned:
            locked = 'Camera' if settings.pinned_camera_only else 'Ray'
            options.label(text=f'{locked} locked at frame {settings.pinned_frame:g}', icon='LOCKED')
            if settings.pinned_camera_name:
                options.label(text=settings.pinned_camera_name, icon='OUTLINER_OB_CAMERA', translate=False)


classes = (MVT_DepthSettings, MVT_OT_depth_pin, MVT_OT_depth_mode,
           MVT_OT_depth_adjust, MVT_GGT_depth, MVT_GT_depth_exit, MVT_GGT_depth_exit, MVT_PT_depth)

depth_handlers = (
    (bpy.app.handlers.load_pre, close_depth_modes),
    (bpy.app.handlers.save_pre, restore_gizmos_for_save),
    (bpy.app.handlers.save_post, resume_gizmos_after_save),
    (bpy.app.handlers.save_post_fail, resume_gizmos_after_save),
)


def register():
    global _keymap, _keymap_item
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mvt_depth = PointerProperty(type=MVT_DepthSettings)
    if not bpy.app.background:
        for handlers, callback in depth_handlers:
            handlers.append(callback)
        keyconfig = bpy.context.window_manager.keyconfigs.addon
        if keyconfig:
            _keymap = keyconfig.keymaps.new(name='Object Mode', space_type='EMPTY')
            _keymap_item = _keymap.keymap_items.new('mvt.depth_adjust', 'G', 'PRESS', head=True)


def unregister():
    global _keymap, _keymap_item
    if _active is not None:
        _active.cancel(bpy.context)
    if not bpy.app.background:
        close_depth_modes()
        for handlers, callback in depth_handlers:
            handlers.remove(callback)
        if _keymap_item is not None:
            _keymap.keymap_items.remove(_keymap_item)
            _keymap = _keymap_item = None
    del bpy.types.Scene.mvt_depth
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
