from math import pi
import meshcat
import meshcat.geometry as geom
import numpy as np
import pinocchio as pin

from math import pi
from numpy.linalg import norm, pinv
from pinocchio.utils import *
from numpy import cross


def skew(p):
    return np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])


def closestPointsSegments(p1, q1, p2, q2, eps=1e-12):
    """Closest points between segments [p1,q1] and [p2,q2] (Ericson, RTCD 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= eps and e <= eps:
        return p1, p2
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            b = d1 @ d2
            denom = a * e - b * b
            s = np.clip((b * f - c * e) / denom, 0.0, 1.0) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return p1 + d1 * s, p2 + d2 * t



class Visual:
    """
    Class representing one 3D mesh of the robot, to be attached to a joint. The class
    contains:
    * the name of the 3D objects inside Gepetto viewer.
    * the ID of the joint in the kinematic tree to which the body is attached.
    * the placement of the body with respect to the joint frame.
    This class is only used in the list Robot.visuals (see below).

    The visual are supposed mostly to be capsules. In that case, the object also
    contains radius and length of the capsule.
    The collision checking computes collision test, distance, and witness points.
    Using the supporting robot, the collision Jacobian returns a 1xN matrix
    corresponding to the normal direction.
    """

    def __init__(self, name, jointParent, placement, radius=0.1, length=None):
        """Length and radius are used in case of capsule objects"""
        self.namename = name  # Name in gepetto viewer
        self.jointParentjointParent = jointParent  # ID (int) of the joint
        self.placementplacement = placement  # placement of the body wrt joint, i.e. bodyMjoint
        if length is not None:
            self.lengthlength = length
            self.radiusradius = radius

    def place(self, display, oMjoint):
        oMbody = oMjoint * self.placementplacement
        display.place(self.namename, oMbody, False)

    def isCapsule(self):
        return hasattr(self, "lengthlength") and hasattr(self, "radiusradius")
    
    def collision(self, c2, data=None, oMj1=None, oMj2=None):
        """Distance between two capsules (segment-segment distance minus radii).
        Also stores the witness points (self.ww, c2.ww), the contact frame
        (self.RR, c2.RR, whose z axis is the normal from c2 to self) and the distance."""
        if data is not None:
            oMj1 = data.oMi[self.jointParentjointParent]
            oMj2 = data.oMi[c2.jointParentjointParent]
        M1 = oMj1 * self.placementplacement
        M2 = oMj2 * c2.placementplacement
        assert self.isCapsule() and c2.isCapsule()
        l1 = self.lengthlength
        r1 = self.radiusradius
        l2 = c2.lengthlength
        r2 = c2.radiusradius

        # Segment ends of both capsule axes (capsules are aligned with local z).
        a1 = M1.act(np.array([0, 0, -l1 / 2]))
        a2 = M1.act(np.array([0, 0, +l1 / 2]))
        b1 = M2.act(np.array([0, 0, -l2 / 2]))
        b2 = M2.act(np.array([0, 0, +l2 / 2]))

        pa, pb = closestPointsSegments(a1, a2, b1, b2)

        dist = norm(pa - pb) - (r1 + r2)
        if norm(pa - pb) > 1e-6:
            # Normal from b to a, witness points on the capsule surfaces.
            n = (pa - pb) / norm(pa - pb)
            wa = pa - n * r1
            wb = pb + n * r2

            # Contact frame: z axis = normal.
            x = np.array([1.0, 0, 0])
            if norm(cross(n, x)) < 1e-2:
                x = np.array([0, 1.0, 0])
            e1 = cross(n, x)
            e1 /= norm(e1)
            e2 = cross(n, e1)
            R = np.column_stack([e1, e2, n])

            self.distdist = dist
            c2.distdist = dist
            self.ww = wa
            c2.ww = wb
            self.RR = R
            c2.RR = R

        return dist

    def jacobian(self, c2, robot, q):
        """1xnv Jacobian of the distance: d(dist)/dt = J @ vq.
        Assumes collision() has just been called and that the joint Jacobians
        are up to date (pin.computeJointJacobians(model, data, q))."""
        model, data = robot.modelmodel, robot.datadata
        Ja = pin.getJointJacobian(model, data, self.jointParentjointParent, pin.WORLD)
        Jb = pin.getJointJacobian(model, data, c2.jointParentjointParent, pin.WORLD)

        # Linear velocity of a point p attached to the joint: v_O + w x p
        Jpa = Ja[:3, :] - skew(self.ww) @ Ja[3:, :]
        Jpb = Jb[:3, :] - skew(c2.ww) @ Jb[3:, :]

        n = self.RR[:, 2]
        J = n @ (Jpa - Jpb)
        return J.reshape(1, -1)

    def displayCollision(self, viewer, name="world/wa"):
        viewer.viewer.gui.setVisibility(name, "ON")
        viewer.place(name, pin.SE3(self.RR, self.ww))

class MeshcatGUI:
    def __init__(self, display):
        self.display = display

    def addSphere(self, name, radius, color):
        path = self.display._path(name)
        self.display.vis[path].set_object(
            geom.Sphere(radius), self.display._material(color)
        )

    def addBox(self, name, x, y, z, color):
        path = self.display._path(name)
        self.display.vis[path].set_object(
            geom.Box([x, y, z]), self.display._material(color)
        )

    def addCylinder(self, name, height, radius, color):
        path = self.display._path(name)
        self.display.vis[path + "/shape"].set_object(
            geom.Cylinder(height, radius), self.display._material(color)
        )
        # Meshcat oriente les cylindres suivant Y ; on les aligne sur Z.
        T = np.eye(4)
        T[:3, :3] = rotate("x", pi / 2)
        self.display.vis[path + "/shape"].set_transform(T)

    def addCapsule(self, name, radius, length, color):
        path = self.display._path(name)
        material = self.display._material(color)

        self.display.vis[path + "/cylinder"].set_object(
            geom.Cylinder(length, radius), material
        )
        T = np.eye(4)
        T[:3, :3] = rotate("x", pi / 2)
        self.display.vis[path + "/cylinder"].set_transform(T)

        self.display.vis[path + "/sphere_top"].set_object(
            geom.Sphere(radius), material
        )
        self.display.vis[path + "/sphere_bottom"].set_object(
            geom.Sphere(radius), material
        )

        T_top = np.eye(4)
        T_top[2, 3] = length / 2
        T_bottom = np.eye(4)
        T_bottom[2, 3] = -length / 2

        self.display.vis[path + "/sphere_top"].set_transform(T_top)
        self.display.vis[path + "/sphere_bottom"].set_transform(T_bottom)

    def setVisibility(self, name, visibility):
        self.display.vis[self.display._path(name)].set_property(
            "visible", visibility == "ON"
        )

    def refresh(self):
        pass


class MeshcatDisplay:
    def __init__(self):
        self.vis = meshcat.Visualizer().open()
        self.viewer = type("ViewerWrapper", (), {})()
        self.viewer.gui = MeshcatGUI(self)

    def _path(self, name):
        return name.strip("/")

    def _material(self, color):
        rgb = color[:3]
        hex_color = (
            (int(rgb[0] * 255) << 16)
            | (int(rgb[1] * 255) << 8)
            | int(rgb[2] * 255)
        )
        return geom.MeshPhongMaterial(
            color=hex_color,
            opacity=color[3],
            transparent=color[3] < 1.0
        )

    def place(self, name, M, refresh=True):
        self.vis[self._path(name)].set_transform(M.homogeneous)


class Robot:
    """
    Define a class Robot with 7DOF (shoulder=3 + elbow=1 + wrist=3).
    The configuration is nq=7. The velocity is the same.
    The members of the class are:
    * viewer: a display encapsulating a gepetto viewer client to create 3D objects and
    place them.
    * model: the kinematic tree of the robot.
    * data: the temporary variables to be used by the kinematic algorithms.
    * visuals: the list of all the 'visual' 3D objects to render the robot, each element
    of the list being an object Visual (see above).

    CollisionPairs is a list of visual indexes.
    Reference to the collision pair is used in the collision test and jacobian of the
    collision (which are simply proxy method to methods of the visual class).
    """

    def __init__(self):
        self.viewerviewer = MeshcatDisplay()
        self.visualsvisuals = []
        self.modelmodel = pin.Model()
        self.createHand()
        self.datadata = self.modelmodel.createData()
        self.q0q0 = zero(self.modelmodel.nq)
        # self.q0[3] = 1.0
        self.v0v0 = zero(self.modelmodel.nv)
        self.collisionPairscollisionPairs = []

    def createHand(self, root_id=0, prefix="", joint_placement=None):
        def trans(x, y, z):
            return pin.SE3(eye(3), np.array([x, y, z]))

        def inertia(m, c):
            return pin.Inertia(m, np.array(c, np.double), eye(3) * m**2)

        def joint_name(body):
            return prefix + body + "_joint"

        def body_name(body):
            return "world/" + prefix + body

        color = [red, green, blue, transparency] = [1, 1, 0.78, 1.0]
        joint_id = root_id
        cm = 1e-2

        joint_placement = (
            joint_placement if joint_placement is not None else pin.SE3.Identity()
        )
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("wrist")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(3, [0, 0, 0]), pin.SE3.Identity()
        )

        L, W, H = 3 * cm, 5 * cm, 1 * cm
        self.viewerviewer.viewer.gui.addSphere(body_name("wrist"), 0.02, color)
        self.viewerviewer.viewer.gui.addBox(body_name("wpalm"), L / 2, W / 2, H, color)
        self.visualsvisuals.append(Visual(body_name("wpalm"), joint_id, trans(L / 2, 0, 0)))

        self.viewerviewer.viewer.gui.addCapsule(body_name("wpalmb"), H, W, color)
        self.visualsvisuals.append(
            Visual(
                body_name("wpalmb"),
                joint_id,
                pin.SE3(rotate("x", pi / 2), zero(3)),
                H,
                W,
            )
        )

        self.viewerviewer.viewer.gui.addCapsule(body_name("wpalmt"), H, W, color)
        pos = pin.SE3(rotate("x", pi / 2), np.array([L, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("wpalmt"), joint_id, pos, H, W))

        self.viewerviewer.viewer.gui.addCapsule(body_name("wpalml"), H, L, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([L / 2, -W / 2, 0]))
        self.visualsvisuals.append(Visual(body_name("wpalml"), joint_id, pos, H, L))

        self.viewerviewer.viewer.gui.addCapsule(body_name("wpalmr"), H, L, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([L / 2, +W / 2, 0]))
        self.visualsvisuals.append(Visual(body_name("wpalmr"), joint_id, pos, H, L))

        joint_placement = pin.SE3(eye(3), np.array([5 * cm, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("palm")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(2, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("palm2"), 1 * cm, W, color)
        self.visualsvisuals.append(
            Visual(
                body_name("palm2"),
                joint_id,
                pin.SE3(rotate("x", pi / 2), zero(3)),
                H,
                W,
            )
        )

        FL = 4 * cm
        palmIdx = joint_id

        joint_placement = pin.SE3(eye(3), np.array([2 * cm, W / 2, 0]))
        joint_id = self.modelmodel.addJoint(
            palmIdx, pin.JointModelRY(), joint_placement, joint_name("finger11")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("finger11"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger11"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger12")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )

        self.viewerviewer.viewer.gui.addCapsule(body_name("finger12"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger12"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL - 2 * H, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger13")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.3, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addSphere(body_name("finger13"), H, color)
        self.visualsvisuals.append(
            Visual(body_name("finger13"), joint_id, trans(2 * H, 0, 0), H, 0)
        )

        joint_placement = pin.SE3(eye(3), np.array([2 * cm, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            palmIdx, pin.JointModelRY(), joint_placement, joint_name("finger21")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("finger21"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger21"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger22")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("finger22"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger22"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL - H, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger23")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.3, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addSphere(body_name("finger23"), H, color)
        self.visualsvisuals.append(
            Visual(body_name("finger23"), joint_id, trans(H, 0, 0), H, 0)
        )

        joint_placement = pin.SE3(eye(3), np.array([2 * cm, -W / 2, 0]))
        joint_id = self.modelmodel.addJoint(
            palmIdx, pin.JointModelRY(), joint_placement, joint_name("finger31")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("finger31"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger31"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger32")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("finger32"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("y", pi / 2), np.array([FL / 2 - H, 0, 0]))
        self.visualsvisuals.append(Visual(body_name("finger32"), joint_id, pos, H, FL - 2 * H))

        joint_placement = pin.SE3(eye(3), np.array([FL - 2 * H, 0, 0]))
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRY(), joint_placement, joint_name("finger33")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.3, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addSphere(body_name("finger33"), H, color)
        self.visualsvisuals.append(
            Visual(body_name("finger33"), joint_id, trans(2 * H, 0, 0), H, 0)
        )

        joint_placement = pin.SE3(eye(3), np.array([1 * cm, -W / 2 - H * 1.5, 0]))
        joint_id = self.modelmodel.addJoint(
            1, pin.JointModelRY(), joint_placement, joint_name("thumb1")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.5, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("thumb1"), H, 2 * cm, color)
        pos = pin.SE3(
            rotate("z", pi / 3) @ rotate("x", pi / 2), np.array([1 * cm, -1 * cm, 0])
        )
        self.visualsvisuals.append(Visual(body_name("thumb1"), joint_id, pos, H, 2 * cm))

        joint_placement = pin.SE3(
            rotate("z", pi / 3) @ rotate("x", pi), np.array([3 * cm, -1.8 * cm, 0])
        )
        joint_id = self.modelmodel.addJoint(
            joint_id, pin.JointModelRZ(), joint_placement, joint_name("thumb2")
        )
        self.modelmodel.appendBodyToJoint(
            joint_id, inertia(0.4, [0, 0, 0]), pin.SE3.Identity()
        )
        self.viewerviewer.viewer.gui.addCapsule(body_name("thumb2"), H, FL - 2 * H, color)
        pos = pin.SE3(rotate("x", pi / 3), np.array([-0.7 * cm, 0.8 * cm, -0.5 * cm]))
        self.visualsvisuals.append(Visual(body_name("thumb2"), joint_id, pos, H, FL - 2 * H))

        # Prepare some patches to represent collision points. Yet unvisible.
        for i in range(10):
            self.viewerviewer.viewer.gui.addCylinder(
                f"world/wa{i}", 0.01, 0.003, [1.0, 0, 0, 1]
            )
            self.viewerviewer.viewer.gui.addCylinder(
                f"world/wb{i}", 0.01, 0.003, [1.0, 0, 0, 1]
            )
            self.viewerviewer.viewer.gui.setVisibility(f"world/wa{i}", "OFF")
            self.viewerviewer.viewer.gui.setVisibility(f"world/wb{i}", "OFF")

    def checkCollision(self, pairIndex):
        ia, ib = self.collisionPairscollisionPairs[pairIndex]
        va = self.visualsvisuals[ia]
        vb = self.visualsvisuals[ib]
        dist = va.collision(vb, self.datadata)
        return dist

    def collisionJacobian(self, pairIndex, q):
        ia, ib = self.collisionPairscollisionPairs[pairIndex]
        va = self.visualsvisuals[ia]
        vb = self.visualsvisuals[ib]
        return va.jacobian(vb, self, q)

    def displayCollision(self, pairIndex, meshIndex, onlyOne=False):
        ia, ib = self.collisionPairscollisionPairs[pairIndex]
        va = self.visualsvisuals[ia]
        vb = self.visualsvisuals[ib]
        va.displayCollision(self.viewerviewer, f"world/wa{meshIndex}")
        vb.displayCollision(self.viewerviewer, f"world/wb{meshIndex}")
        self.viewerviewer.viewer.gui.setVisibility(f"world/wa{meshIndex}", "ON")
        self.viewerviewer.viewer.gui.setVisibility(f"world/wb{meshIndex}", "ON")

    def display(self, q):
        pin.forwardKinematics(self.modelmodel, self.datadata, q)
        for visual in self.visualsvisuals:
            visual.place(
            self.viewerviewer,
            self.datadata.oMi[visual.jointParentjointParent]
        )
        self.viewerviewer.viewer.gui.refresh()

