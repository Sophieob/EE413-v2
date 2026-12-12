# UR5e Sorting Workcell

A camera-guided pick-and-place system for sorting coloured cubes and upright white cans using a UR5e robot arm, an Intel RealSense camera, and a conveyor.

The project combines camera-based object detection, camera-to-robot calibration, workspace and drop-position setup, robot motion, gripper control, and optional conveyor operation.

> **Safety:** This project controls physical robot hardware. Start with the robot and conveyor in a safe state, keep people and objects clear of the work envelope, and supervise all motion. Check the emergency stop, tool/TCP, payload, workspace limits, and taught positions before running. Test with `--hover` before allowing gripping. Do not use `--auto` until supervised operation has been verified.

## Workcell overview

- **UR5e robot:** performs pick-and-place motions.
- **RealSense camera:** supplies colour and depth frames used to locate objects.
- **Workspace region:** limits the area where objects are considered for picking.
- **Pick area:** contains coloured cubes and cans.
- **Drop positions:** cubes are stacked by colour and cans are placed in their designated position.
- **Conveyor:** can be operated through the command-line interface.
- **Operator CLI:** runs calibration, setup, checking, detection, gripper tests, conveyor operation, and sorting.

See the workcell layout and software architecture diagrams in the repository for the physical arrangement and main software/data flows.

## Workcell diagrams

### Physical workcell layout

This diagram shows the UR5e base, conveyor, camera field of view, pick area, drop pallets, and the illustrated reach limits.

![UR5e sorting workcell layout](readme-images/workcell-layout.webp)

### Software architecture

This diagram shows the perception and sorting flow, robot-motion components, and setup/calibration data flow.

![UR5e sorting software architecture](readme-images/software-architecture.webp)

## Main files

| File | Purpose |
|---|---|
| `sort_blocks.py` | Main application: calibration, detection, setup, robot and gripper control, conveyor operation, and sorting workflow. |
| `run_sorting.sh` | Shell launcher for running the application on the intended Mac setup. |
| `hand_eye_calibration.json` | Camera-to-robot-base transform saved by calibration, if generated. Alternative calibration formats may also be recognised. |
| `workspace_roi.json` | Saved workspace-region selection, if generated. |
| `robot_setup.json` | Saved workspace, HOME pose, and drop-position setup for the standard tool. |
| `robot_setup_soft.json` | Separate setup for the soft gripper, if configured. |
| `OpenRG2_12.urp`, `CloseRG2_12.urp` | UR robot programs used to open and close the RG2 gripper; these must be available on the robot/controller as expected by the code. |

Configuration and calibration files may be created during setup and calibration. Use files appropriate for your physical workcell; do not copy calibration or robot pose values from another installation without validating them.

## Requirements

Confirm exact versions and dependencies against the current code and lab environment. The application uses:

- Python 3
- OpenCV (`cv2`)
- NumPy
- Intel RealSense SDK and Python bindings (`pyrealsense2`)
- UR robot communication/control libraries used by the script (including `rtde_control`, `rtde_receive`, and/or `rtde_io`, where required)
- A compatible UR5e controller and network connection
- The configured gripper and its robot-side programs
- Conveyor hardware and its configured control interface, if used

Install dependencies in the environment approved for the robot workstation. Camera SDK and robot-control packages can be platform- and version-specific; do not assume a Mac development environment is interchangeable with the Linux robot workstation.

## Setup

1. Clone the repository and enter its directory.
2. Install project dependencies in the intended environment.
3. Connect the RealSense camera and verify that it is detected.
4. Verify the robot IP address and controller connectivity. The default IP configured in the code is `192.168.77.2`; change it only if your workcell uses a different address.
5. Confirm the correct tool/gripper is mounted and the matching setup file and robot-side gripper programs are available.
6. Run camera-to-robot calibration if no valid calibration file exists.
7. Teach and save the workspace, HOME pose, and drop positions.
8. Check calibration and taught poses, then test detection and gripper operation before attempting a pick-and-place cycle.

Do not run setup or calibration casually on a live robot. Follow the lab's calibration procedure and verify every taught pose before motion.

## Command-line usage

Run commands from the project directory. The script accepts these commands:

```bash
python3 sort_blocks.py calibrate
python3 sort_blocks.py check
python3 sort_blocks.py setup
python3 sort_blocks.py setup --drops
python3 sort_blocks.py detect
python3 sort_blocks.py detect --reselect
python3 sort_blocks.py gripper
python3 sort_blocks.py conveyor
python3 sort_blocks.py run
```

### Command reference

| Command | Purpose |
|---|---|
| `calibrate` | Perform camera-to-robot calibration and save the transform. |
| `check` | Check calibration and the taught HOME pose. Verify the implementation before relying on any assumptions about hardware access or motion. |
| `setup` | Teach or configure the workspace, HOME pose, and drop positions. |
| `setup --drops` | Re-teach only the drop positions. |
| `detect` | Display detected object positions in robot-base coordinates. |
| `detect --reselect` | Select the workspace region again. |
| `gripper` | Test gripper open/close operation. |
| `conveyor` | Run the conveyor test/operation. |
| `run` | Start sorting, asking for confirmation before each pick by default. |

Options can be combined with commands as supported by the CLI:

```bash
python3 sort_blocks.py run --hover
python3 sort_blocks.py run --auto
python3 sort_blocks.py run --cubes
python3 sort_blocks.py run --cans
python3 sort_blocks.py run --cans --tool soft
python3 sort_blocks.py run --ip 192.168.77.2
```

- `--hover`: move above detected objects without gripping; use this as a supervised motion check.
- `--auto`: skip per-pick confirmation. Use only after the complete workflow has been tested and approved.
- `--cubes`: handle cubes with the RG2 gripper.
- `--cans`: handle cans.
- `--tool soft`: select the soft-gripper configuration where supported.
- `--drops`: re-teach drop positions during `setup`.
- `--no-tcp-check`: skips TCP verification; avoid disabling safety-related checks unless the responsible lab supervisor has approved it.
- `--ip`: override the configured robot IP.
- `--reselect`: redraw/reselect the workspace region during detection.

The shell launcher may be used on the Mac as configured by the project. Check its current contents before relying on launcher-specific behaviour or permissions.

## Typical workflow

1. **Calibrate:** create or verify the camera-to-robot transform.
2. **Check:** inspect calibration quality and taught HOME pose.
3. **Set up:** teach the workspace, HOME pose, and drop positions.
4. **Detect:** confirm object detections and robot-base coordinates make sense.
5. **Test gripper and conveyor:** test each subsystem separately with the workcell safe.
6. **Hover test:** use `run --hover` to verify approach locations without gripping.
7. **Supervised sorting:** run `run` and confirm each pick manually.
8. **Automatic sorting:** only consider `run --auto` after supervised trials have succeeded and the lab's safety process permits it.

## Coordinate frames and calibration

The camera initially observes objects in its own coordinate frame. The calibration transform maps camera-frame points into the robot base frame so the robot can approach detected positions. Camera coordinates and robot-base coordinates are not interchangeable.

Calibration depends on camera mounting, robot setup, and workcell geometry. Recalibrate and recheck the setup if the camera, robot, table, tool, or mounting arrangement changes. Confirm coordinate axes, units (metres), table height, tool centre point (TCP), and reach/workspace limits before robot motion.

## Troubleshooting

- **Camera not detected:** check the USB connection, RealSense SDK/bindings, device permissions, and whether another process is using the camera.
- **Robot connection fails:** verify the robot IP, network route, controller state, and ports/libraries used by the current script.
- **Detections are inaccurate:** check lighting, object visibility, camera alignment, depth quality, workspace selection, and calibration.
- **Robot approaches the wrong position:** stop the operation; recheck the calibration transform, coordinate frames, taught positions, TCP, units, and workspace limits before trying again.
- **Gripper does not operate:** verify the correct gripper is mounted, the matching robot-side programs exist, and the configured tool/setup is selected.
- **Conveyor does not operate:** check the hardware connection and control interface configured in the current code.

Do not work around an error by bypassing a safety check or increasing motion limits without understanding the cause.

## Known limitations and validation

- This README documents the intended workflow and CLI options visible in the project code; it does not certify the hardware, calibration, or robot motion.
- Test the current code on the intended workstation and hardware before a demonstration.
- Keep local calibration, workspace, robot setup, and tool settings backed up and specific to the workcell.
- Do not commit credentials or machine-specific secrets. Review calibration/setup files before sharing them publicly.

## Repository

[Sophieob/EE413-v2](https://github.com/Sophieob/EE413-v2)
