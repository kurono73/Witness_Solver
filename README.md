# Witness Solver

**Multi-View Point & Rigid Body Tracking**

Witness Solver reconstructs a 3D trajectory from tracking data for **the same physical point in two or more synchronized camera views**. For example, track the same dot on a prop in Camera A and Camera B, then assign both tracks to a single **Point**. Witness Solver combines the matching observations to estimate the point's 3D position frame by frame.

**Rigid Body** uses several Points set up in **Point** mode on the same object. It combines their reconstructed 3D positions to solve the object's position and rotation. **Ray Depth** adjusts depth while keeping the object's origin in the same place in the reference camera image.

## When to use it

- **Track a handheld prop.** Track several marks on a prop as an actor handles it. Use **Rigid Body** to recover the prop's position and rotation, then attach a CG replacement or effect to the baked motion.
- **Capture body motion from a few points.** Track markers on a performer's wrists, elbows, or knees across synchronized views. Bake their 3D paths to Empties and use them as references when animating a rig.
- **Refine depth in a shot.** Use **Ray Depth** to move an object closer to or farther from the camera while keeping its origin at the same spot in the image.

**When a mark goes out of view**, for example when a hand covers a prop marker, the visible observations can still contribute. If a Point is visible in just one camera, **Automatic Depth** estimates depth from nearby multi-view solves and keeps the Point on the visible camera's ray.

**Rigid Body** can fit the remaining Points and estimate missing rotation from nearby poses. Enable **Fill Missing Poses** to interpolate a gap with a usable pose on each side.

**Mix fixed and moving cameras.** Witness Solver uses existing camera animation frame by frame, so you can combine a matchmoved shot camera with fixed witness cameras. Set the shot camera as **Main Camera** for a Point to keep its reconstructed position aligned with the track in that shot. On solved frames with a valid main-camera observation, the other views help determine depth along the main camera's ray.

## Quick start

**Align the cameras before using Point or Rigid Body.** Use **[PinSolver](https://extensions.blender.org/add-ons/pin-solver/)** or Blender's camera tracking tools to match each perspective camera to its footage. The cameras need to share a coordinate system and scale. Use each clip's **Start Frame** to synchronize the footage.

Open the **Witness** tab in the sidebar (`N`) of the 3D Viewport or Movie Clip Editor. Use **Ray Depth** in the 3D Viewport.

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

Use the lock icon to freeze the current ray. To freeze only the camera pose, lock before selecting a target.
