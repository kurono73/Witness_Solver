# Witness Solver

**Multi-View Point & Rigid Body Tracking**

Witness Solver reconstructs a 3D trajectory from tracking data for **the same physical point in two or more synchronized camera views**. For example, track the same dot on a prop in Camera A and Camera B, then assign both tracks to a single **Point**. Witness Solver combines the matching observations to estimate the point's 3D position frame by frame.

**Rigid Body** uses several Points set up in **Point** mode on the same object. It combines their reconstructed 3D positions to solve the object's position and rotation. **Ray Depth** adjusts depth while keeping the object's origin in the same place in the reference camera image.

## When to use it

- Reconstruct the path of a marker or attachment point from two or more cameras.
- Track a prop or another rigid object using features that stay fixed relative to one another.
- Refine the depth of a tracked object or another scene object from a single camera.

**Align the cameras before using Point or Rigid Body.** Witness Solver works from the camera transforms and lens settings already in the scene. Use **PinSolver** or Blender's camera tracking tools to align the cameras first. The perspective cameras need to share a coordinate system and scale. Use each clip's **Start Frame** to synchronize the footage.

Open the **Witness** tab in the sidebar (`N`) of the 3D Viewport or Movie Clip Editor. Use **Ray Depth** in the 3D Viewport.

## Quick start

### Point

1. In Blender's Movie Clip Editor, track the same physical feature in each synchronized clip. If you use animated Empties instead, place each one along its camera's line of sight to that feature.
2. In **Point** mode, click **+** once for that feature. Set up one **View** per camera with its matching **Tracker** or **Empty**. Repeat with a new Point for each additional feature.
3. Click **Manual Update** (the refresh icon beside **Live Updates**) and scrub the timeline to check the result.
4. Choose **Bake Active Point** or **Bake Visible All**. Assign an **Output Empty** first if you want to use an existing Empty.

### Rigid Body

1. Set up several Points on the same rigid object in **Point** mode. Give them the same **Group** name. You can switch directly to **Rigid Body** after setting up the observations and bake the final object motion there.
2. Switch to **Rigid Body**, add a body, and select that **Point Group**. Assign an unparented **Output Object** with no active constraints, or create an Empty with **+**.
3. On a frame with good observations, align the output to the object and click **Set Reference Pose**. Capture needs at least two distinct points reconstructed from multiple views. A full rotation solve needs three non-collinear points.
4. Scrub to check the motion, then click **Bake Active Rigid Body**.

### Ray Depth

1. In Object Mode, select the object and choose a perspective camera in **Ray Depth**.
2. Click **Edit Depth Along Ray**. Drag the blue gizmo, or press **G** and move the mouse. Hold **Shift** for fine adjustment.
3. Release the mouse after dragging, or click or press **Enter** after using **G**. Press **Esc** to cancel the move. Choose **Exit Ray Depth** when finished.

## UI reference

### Point

| Control | What it does |
| --- | --- |
| **Point list** | Select a point to edit its views and settings. |
| **Point color swatch** | Sets the color of the reconstructed point marker. |
| **Point visibility** (eye icon) | Controls the point's visibility and whether **Bake Visible All** includes it. |
| **Group** | Groups and sorts points by name. Use the same group for points you plan to solve together in **Rigid Body**. |
| **Duplicate** | Adds a point with the selected point's view setup, ready for new tracks or input Empties. |
| **Add View** | Adds a camera observation of the same feature. |
| **View arrows** | Expand or collapse one view or all views together. |
| **Tracker** | Uses an enabled marker from the selected **Clip**, **Tracking Object**, and **Track**. |
| **Empty** | Uses the ray from the camera through the selected Empty. Place the Empty anywhere along that ray. |
| **Undistort** | Uses the clip's lens calibration to correct the tracked position. |
| **Enabled** | Sets whether the view contributes. Animate it to handle dropouts. |
| **Weight** | Sets the view's influence. Animate it as needed. Zero excludes the view. |
| **View color swatch** | Sets the color of that view's ray. |
| **Set Track Color** | Copies the view swatch color to the Movie Clip track. |
| **Main Camera** (Weighted Views) | Fits all valid observations by weight. |
| **Main Camera** (with a camera) | Preserves that view's observed screen position while the other views determine depth. |
| **Single View** (Automatic Depth) | Follows the remaining view with depth estimated from nearby multi-view solves. |
| **Single View** (Hold World Position) | Holds the live output at its last position. |
| **Output Empty** | Assign or create an Empty to receive the reconstructed point. |
| **Drive Output Empty** | Moves the output Empty during live preview. |
| **Reprojection** | Shows the current screen-space error for each valid view in pixels. |

### Rigid Body

| Control | What it does |
| --- | --- |
| **Body list** | Add, remove, or select bodies. Each body has its own output, reference pose, point selection, and weights. |
| **Point Group** | Includes Points in the chosen group by default. Leave it blank for **Manual** selection. |
| **Point selection** (eye icon) | Includes or excludes Points set up in **Point** mode. A Point can contribute to several bodies. |
| **Link icon** | Marks a Point explicitly included from outside the selected group. |
| **Filter** | Shows the group's Points and any Points explicitly included. |
| **Weight** | Sets a Point's influence on this body. Zero excludes it. |
| **Residual** | Shows the distance from a reconstructed Point to its predicted position, in Blender units. |
| **Output Object** | Assign the object that receives the pose or create an Empty with **+**. |
| **Drive Output Object** | Applies the pose to the output during live preview. |
| **Set Reference Pose** | Captures the output's pose and the point layout on the current frame, then enables **Drive Output Object**. |
| **Estimate Missing Rotation** | Uses nearby solved poses to estimate rotation when the current points only constrain an axis or position. |
| **Fill Missing Poses** | Interpolates gaps with a usable pose on each side. |
| **Estimated Point Weight** | Controls how much points with single-view estimated depth contribute. The default of zero excludes them. |

### Shared controls

| Control | What it does |
| --- | --- |
| **Live Updates** | Updates the preview to follow the current frame. |
| **Manual Update** | Rebuilds depth, gap estimates, and timeline quality after input edits or reopening the file. |
| **Overlays** (monitor icon) | Toggles Witness Solver overlays together. |
| **Solved Points** | Shows the reconstructed point markers. |
| **View Rays** | Draws each valid observation ray. |
| **Timeline Quality** (Point) | Shows the Point solve status on the timeline. |
| **Pose Axes** (Rigid Body) | Shows the solved orientation in the viewport. |
| **Solve Quality** (Rigid Body) | Shows pose quality on the timeline and residual lines in the viewport. |
| **Custom Range** | Uses **In** and **Out** for baking. With this off, baking uses the scene range. |
| **In and Out buttons** | Copy the current frame to the corresponding bake range boundary. |
| **Preview Range** (clock icon) | Toggles Blender's preview range and syncs it to **In** and **Out**. |
| **Bake Active Point** | Writes location keys for the selected Point and creates an output Empty if needed. |
| **Bake Visible All** | Writes location keys for every visible Point and creates output Empties as needed. |
| **Bake Active Rigid Body** | Writes location and rotation keys directly to the active body's output. |
| **Baked keys** | Play as standard Blender animation. Rebaking preserves keys outside the chosen range. |
| **Options** | Opens the solve and display settings below Bake. |
| **Min Angle** | Rejects a solve when the observation rays have too little parallax. |
| **Max Ray RMS** | Limits the fit error in Blender units. Zero disables the limit. |
| **Point Style** and **Point Size (px)** | Set the shape and size of reconstructed markers in the viewport. |
| **Ray Style**, **Line Width**, and **Line Opacity** | Set the pattern, thickness, and opacity of observation rays. |
| **Pose Axis Scale** and **Pose Axis Width** | Set the size and line thickness of rigid-body axes. |

### Ray Depth

| Control | What it does |
| --- | --- |
| **Camera** | Sets the scene's active perspective camera. |
| **Lock to Frame** (with a target) | Locks the ray through the selected target. |
| **Lock to Frame** (camera only) | Locks the camera pose. The ray follows the target's position on each frame. |
| **Locked frame and camera** | Shows the saved reference. This reference stays fixed when you switch the scene camera. |
| **Keep Screen Size** | Adjusts scale to keep the object's apparent size as it moves. |
| **Insert Keyframe** | Keys location and rotation on confirmation, plus scale if it changed. |
