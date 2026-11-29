
import numpy as np
import pinocchio as pin

from pinocchio.robot_wrapper import RobotWrapper
from pinocchio.utils import eye
from pinocchio.visualize import MeshcatVisualizer


class MobileRobotWrapper(RobotWrapper):
    """
    Mobile UR5 robot:
      - 3 velocity DOF for the planar mobile base
      - 6 velocity DOF for the UR5 arm

    Configuration:
      - nq = 10 (4 planar + 6 arm)
      - nv = 9  (3 planar + 6 arm)

    Operational frames:
      - mobile
      - tool
    """

    def __init__(self, urdf, pkgs):
        # Load the URDF with a planar joint as the root joint
        self.initFromURDF(
            urdf,
            pkgs,
            pin.JointModelPlanar()
        )

        # Raise the UR5 above the mobile base
        M0 = pin.SE3(
            eye(3),
            np.array([0.0, 0.0, 0.6])
        )

        self.model.jointPlacements[2] = (
            M0 * self.model.jointPlacements[2]
        )

        self.visual_model.geometryObjects[0].placement = (
            M0 * self.visual_model.geometryObjects[0].placement
        )

        self.visual_data.oMg[0] = (
            M0 * self.visual_data.oMg[0]
        )

        # Mobile operational frame
        basisMop = pin.SE3(
            eye(3),
            np.array([0.3, 0.0, 0.1])
        )

        self.model.addFrame(
            pin.Frame(
                "mobile",
                1,
                1,
                basisMop,
                pin.FrameType.OP_FRAME
            )
        )

        # Tool operational frame
        effMop = pin.SE3(
            eye(3),
            np.array([0.0, 0.08, 0.095])
        )

        self.model.addFrame(
            pin.Frame(
                "tool",
                6,
                6,
                effMop,
                pin.FrameType.OP_FRAME
            )
        )

        # Recreate data after adding frames
        self.data = self.model.createData()

        # Keep frame indices for later use
        self.IDX_MOBILE = self.model.getFrameId("mobile")
        self.IDX_TOOL = self.model.getFrameId("tool")

        # MeshCat objects will be initialized in initDisplay
        self.viz = None
        # self.viewer = None

    def initDisplay(self, loadModel=True):
        """
        Initialize the MeshCat visualizer and display the robot.
        """

        # Explicitly use MeshCat, not Gepetto
        self.viz = MeshcatVisualizer(
            self.model,
            self.collision_model,
            self.visual_model
        )

        self.viz.initViewer(open=True)

        if loadModel:
            self.viz.loadViewerModel()

        self._meshcat_viewer = self.viz.viewer

        # Mobile base: orange box
        import meshcat.geometry as geometry
        import meshcat

        self._meshcat_viewer["mobile/base"].set_object(
            geometry.Box([0.25, 0.25, 0.25]),
            meshcat.geometry.MeshLambertMaterial(
                color=0xD95F02
            )
        )

        # Two wheels
        wheel_material = meshcat.geometry.MeshLambertMaterial(
            color=0x222222
        )

        self._meshcat_viewer["mobile/wheel1"].set_object(
            geometry.Cylinder(0.45, 0.05),
            wheel_material
        )

        self._meshcat_viewer["mobile/wheel2"].set_object(
            geometry.Cylinder(0.45, 0.05),
            wheel_material
        )

        # Fixed positions relative to the mobile base
        T_base = np.eye(4)
        T_base[2, 3] = 0.35

        T_wheel1 = np.eye(4)
        T_wheel1[0, 3] = 0.15
        T_wheel1[2, 3] = 0.05

        T_wheel2 = np.eye(4)
        T_wheel2[0, 3] = -0.15
        T_wheel2[2, 3] = 0.05

        self._meshcat_viewer["mobile/base"].set_transform(T_base)
        self._meshcat_viewer["mobile/wheel1"].set_transform(T_wheel1)
        self._meshcat_viewer["mobile/wheel2"].set_transform(T_wheel2)

        import meshcat.geometry as geometry

        axis_materials = [
            geometry.MeshBasicMaterial(color=0xFF0000),
            geometry.MeshBasicMaterial(color=0x00FF00),
            geometry.MeshBasicMaterial(color=0x0000FF)
        ]

        for frame_name in ["mobile", "tool"]:
            for i, material in enumerate(axis_materials):
                self._meshcat_viewer[f"frames/{frame_name}/axis_{i}"].set_object(
                    geometry.Cylinder(0.1, 0.005),
                    material
                )
        print("MeshCat initialized.")


    def display(self, q):
        if self.viz is None:
            raise RuntimeError("Call initDisplay() first.")

        # Update the UR5 and display it in MeshCat
        self.viz.display(q)

        # Update forward kinematics
        pin.framesForwardKinematics(self.model, self.data, q)

        # Mobile base placement
        M1 = self.data.oMi[1]

        self._meshcat_viewer["mobile"].set_transform(M1.homogeneous)

        # Update operational frames
        M_basis = self.data.oMf[self.IDX_MOBILE]
        M_tool = self.data.oMf[self.IDX_TOOL]

        self._meshcat_viewer["frames/mobile"].set_transform(
            M_basis.homogeneous
        )

        self._meshcat_viewer["frames/tool"].set_transform(
            M_tool.homogeneous
        )

