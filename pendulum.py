"""
Create a simulation environment for a N-pendulum.
Example of use:

env = Pendulum(N)
env.reset()

for i in range(1000):
    env.step(np.zeros(env.nu))
    env.render()

Visualization uses MeshCat (through pinocchio.visualize.MeshcatVisualizer).
Open the URL printed in the terminal to see the robot.
"""

import time

import coal
import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer


class Pendulum:
    """
    Define a N-pendulum (N revolute joints around Y).
    The members of the class are:
    * model: the kinematic tree of the robot.
    * data: the temporary variables to be used by the kinematic algorithms.
    * visual_model: the geometry model (spheres + capsules) used for rendering.
    * viz: the MeshCat visualizer (created lazily on first display).

    The state x = [q, v] is a 1-D numpy array of size nx = nq + nv.
    """

    def __init__(self, nbJoint=1, withDisplay=True):
        """Create a Pinocchio model of a N-pendulum, with N the argument <nbJoint>."""
        self.model = pin.Model()
        self.visual_model = pin.GeometryModel()
        self.createPendulum(nbJoint)
        self.data = self.model.createData()
        self.tipId = self.model.getFrameId("tip")

        self.q0 = np.zeros(self.model.nq)

        self.DT = 5e-2  # Step length
        self.NDT = 2  # Number of Euler steps per integration (internal)
        self.Kf = 0.10  # Friction coefficient
        self.vmax = 8.0  # Max velocity (clipped if larger)
        self.umax = 2.0  # Max torque   (clipped if larger)
        self.withSinCos = False  # If true, state is [cos(q),sin(q),qdot], else [q,qdot]

        self.viz = None
        if withDisplay:
            self.initDisplay()

    def createPendulum(self, nbJoint, rootId=0, prefix="", jointPlacement=None):
        color = np.array([1.0, 1.0, 0.78, 1.0])
        colorred = np.array([1.0, 0.0, 0.0, 1.0])

        jointId = rootId
        jointPlacement = (
            jointPlacement if jointPlacement is not None else pin.SE3.Identity()
        )
        length = 1.0
        mass = length
        inertia = pin.Inertia(
            mass,
            np.array([0.0, 0.0, length / 2]),
            mass / 5 * np.diagflat([1e-2, length**2, 1e-2]),
        )

        for i in range(nbJoint):
            istr = str(i)
            name = prefix + "joint" + istr
            jointName = name + "_joint"
            jointId = self.model.addJoint(
                jointId, pin.JointModelRY(), jointPlacement, jointName
            )
            self.model.appendBodyToJoint(jointId, inertia, pin.SE3.Identity())

            sphere = pin.GeometryObject(
                prefix + "sphere" + istr,
                jointId,
                pin.SE3.Identity(),
                coal.Sphere(0.15),
            )
            sphere.meshColor = colorred
            self.visual_model.addGeometryObject(sphere)

            arm = pin.GeometryObject(
                prefix + "arm" + istr,
                jointId,
                pin.SE3(np.eye(3), np.array([0.0, 0.0, length / 2])),
                coal.Capsule(0.1, 0.8 * length),  # radius, full length (along z)
            )
            arm.meshColor = color
            self.visual_model.addGeometryObject(arm)

            jointPlacement = pin.SE3(np.eye(3), np.array([0.0, 0.0, length]))

        self.model.addFrame(
            pin.Frame("tip", jointId, jointPlacement, pin.FrameType.OP_FRAME)
        )

    def initDisplay(self, open=False):
        """Create the MeshCat visualizer and load the pendulum in it."""
        self.viz = MeshcatVisualizer(self.model, self.visual_model, self.visual_model)
        self.viz.initViewer(open=open)
        self.viz.loadViewerModel(rootNodeName="pendulum")
        self.viz.display(self.q0)

    def display(self, q):
        if self.viz is None:
            self.initDisplay()
        self.viz.display(np.asarray(q, dtype=float).reshape(self.model.nq))

    @property
    def nq(self):
        return self.model.nq

    @property
    def nv(self):
        return self.model.nv

    @property
    def nx(self):
        return self.nq + self.nv

    @property
    def nobs(self):
        return self.nx + self.withSinCos * self.nq

    @property
    def nu(self):
        return self.nv

    def reset(self, x0=None):
        if x0 is None:
            q0 = np.pi * (np.random.rand(self.nq) * 2 - 1)
            v0 = np.random.rand(self.nv) * 2 - 1
            x0 = np.concatenate([q0, v0])
        x0 = np.asarray(x0, dtype=float).flatten()
        assert len(x0) == self.nx
        self.x = x0.copy()
        self.r = 0.0
        return self.obs(self.x)

    def step(self, u):
        assert np.size(u) == self.nu
        _, self.r = self.dynamics(self.x, u)
        return self.obs(self.x), self.r

    def obs(self, x):
        if self.withSinCos:
            q, v = x[: self.nq], x[self.nq :]
            return np.concatenate(
                [np.array([np.cos(qi), np.sin(qi)]) for qi in q] + [v]
            )
        else:
            return x.copy()

    def tip(self, q):
        """Return the altitude of pendulum tip"""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.tipId].translation[2]

    def dynamics(self, x, u, display=False):
        """
        Dynamic function: x,u -> xnext=f(x,y).
        Put the result in x (the initial value is destroyed).
        Also compute the cost of making this step.
        Return x for convenience along with the cost.
        """

        def modulePi(th):
            return (th + np.pi) % (2 * np.pi) - np.pi

        def sumsq(x):
            return np.sum(np.square(x))

        cost = 0.0
        q = modulePi(x[: self.nq])
        v = x[self.nq :].copy()
        u = np.clip(np.reshape(np.asarray(u, dtype=float), self.nu), -self.umax, self.umax)

        DT = self.DT / self.NDT
        for i in range(self.NDT):
            # Forward dynamics: a = M^-1 (tau - b), with tau = u - Kf*v
            a = pin.aba(self.model, self.data, q, v, u - self.Kf * v)

            v += a * DT
            q += v * DT
            cost += (sumsq(q) + 1e-1 * sumsq(v) + 1e-3 * sumsq(u)) * DT

            if display:
                self.display(q)
                time.sleep(1e-4)

        x[: self.nq] = modulePi(q)
        x[self.nq :] = np.clip(v, -self.vmax, self.vmax)

        return x, -cost

    def render(self):
        q = self.x[: self.nq]
        self.display(q)
        time.sleep(self.DT / 10)
