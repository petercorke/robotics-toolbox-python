#!/usr/bin/env python

"""
@author: Jesse Haviland
@author: Peter Corke
"""

from __future__ import annotations

from copy import deepcopy

# import sys
from typing import Any, TypeVar, cast, overload
from typing import Literal as L
from warnings import warn

import numpy as np
import spatialmath.base as smb
from spatialgeometry import (
    CollisionShape,
    CollisionShapeGroup,
    Cylinder,
    SceneNode,
    Shape,
)
from spatialmath import (
    SE2,
    SE3,
    SO3,
    SpatialAcceleration,
    SpatialForce,
    SpatialInertia,
    SpatialVelocity,
)
from spatialmath.base.argcheck import (
    getmatrix,
    getvector,
    verifymatrix,
)

import roboticstoolbox as rtb
from roboticstoolbox.ets.ETS import ETS
from roboticstoolbox.ets.ETS2 import ETS2
from roboticstoolbox.robot.BaseRobot import BaseRobot
from roboticstoolbox.robot.Gripper import Gripper
from roboticstoolbox.robot.Link import BaseLink, Link, Link2
from roboticstoolbox.robot.RobotKinematics import RobotKinematicsMixin
from roboticstoolbox.tools.types import ArrayLike, NDArray

# A generic type variable representing any subclass of BaseLink
LinkType = TypeVar("LinkType", bound=BaseLink)

# Shared default objects for Robot.__init__'s gravity/keywords parameters,
# identity-compared in the clone-from-Robot branch to detect "caller didn't
# override this" (a plain equality/falsy check can't tell a genuine [0, 0,
# -9.81] override apart from the unset default).
_GRAVITY_DEFAULT: list[float] = [0, 0, -9.81]
_KEYWORDS_DEFAULT: list[str] = []


def _rotation_between_vectors(a: ArrayLike, b: ArrayLike) -> SE3:
    """
    Rotation that takes the direction of one vector to the direction of another

    :param a: the vector to rotate, which need not be a unit vector
    :param b: the vector to rotate it to, which need not be a unit vector
    :returns: a pure rotation, as an SE3

    The vectors can be parallel, in which case the result is the identity, or
    antiparallel, in which case it is a half turn about an axis perpendicular to
    both.  Computing the angle with ``arccos`` and the axis with a cross product
    fails for both: the axis is the zero vector, which is rejected by recent
    SpatialMath, and for a dot product of 1.0000000000000002 the angle is NaN.
    """
    return SE3(
        SO3.RotatedVector(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    )


# ==================================================================================== #
# ================= Robot Class ====================================================== #
# ==================================================================================== #


class Robot(BaseRobot[Link], RobotKinematicsMixin):
    """
    Robot manipulator defined by links or an elementary transform sequence

    The robot is made from a list of links, an :class:`~roboticstoolbox.ets.ETS.ETS`
    or another robot.  It can be a tree.  It is the superclass of the robots defined
    by Denavit-Hartenberg parameters, :class:`~roboticstoolbox.robot.DHRobot.DHRobot`,
    and of those loaded from a URDF file.
    """

    _color = True

    # -------------------------------------------------------------------------- #
    # Construction
    # -------------------------------------------------------------------------- #

    def __init__(
        self,
        arg: list[Link] | ETS | Robot,
        gripper_links: Link | list[Link] | None = None,
        name: str = "",
        manufacturer: str = "",
        comment: str = "",
        base: NDArray | SE3 | None = None,
        tool: NDArray | SE3 | None = None,
        gravity: ArrayLike = _GRAVITY_DEFAULT,
        keywords: list[str] | tuple[str, ...] = _KEYWORDS_DEFAULT,
        symbolic: bool = False,
        configs: dict[str, NDArray] | None = None,
        check_jindex: bool = True,
    ) -> None:
        # Process links
        if isinstance(arg, Robot):
            # We're passed a Robot, clone it
            # We need to preserve the parent link as we copy

            # Copy each link within the robot
            links = [deepcopy(link) for link in arg.links]
            gripper_links = []

            for gripper in arg.grippers:
                glinks = []
                for link in gripper.links:
                    glinks.append(deepcopy(link))

                gripper_links.append(glinks[0])
                links = links + glinks

            # Sever parent connection, but save the string
            # The constructor will piece this together for us
            for link in links:
                link._children = []
                if link.parent is not None:
                    link._parent_name = link.parent.name
                    link._parent = None

            # Clone the source robot's own attributes for anything the
            # caller didn't explicitly override (name="" / base=None /
            # etc. are the "not given" markers matching this signature's
            # own defaults above).
            super().__init__(
                links,
                gripper_links=gripper_links,
                name=name or arg.name,
                manufacturer=manufacturer or arg.manufacturer,
                comment=comment or arg.comment,
                base=base if base is not None else arg.base,
                tool=tool if tool is not None else arg.tool,
                gravity=gravity if gravity is not _GRAVITY_DEFAULT else arg.gravity,
                keywords=keywords if keywords is not _KEYWORDS_DEFAULT else arg.keywords,
                symbolic=symbolic,
                configs=configs if configs is not None else arg.configs,
                check_jindex=check_jindex,
            )

            for i, gripper in enumerate(self.grippers):
                gripper.tool = arg.grippers[i].tool.copy()

            self._urdf_filepath = arg.urdf_filepath
        else:
            if isinstance(arg, ETS):
                # We're passed an ETS string
                links = []
                # chop it up into segments, a link frame after every joint
                # split()'s default "last" method folds any base content into
                # the first segment, so `base` is always empty and dropped;
                # `gripper` holds trailing constant content, if any, and
                # becomes one extra static (non-joint) link.
                _, *segs, tail_ets = arg.split()
                if tail_ets:
                    segs.append(tail_ets)
                parent = None
                for j, ets_j in enumerate(segs):
                    elink = Link(ETS(ets_j), parent=parent, name=f"link{j:d}")
                    if (
                        elink.qlim is None
                        and elink.v is not None
                        and elink.v.qlim is not None
                    ):
                        elink.qlim = elink.v.qlim  # pragma nocover
                    parent = elink
                    links.append(elink)

            elif smb.islistof(arg, Link):
                links = arg

            else:
                raise TypeError("arg was invalid, must be List[Link], ETS, or Robot")

            # Initialise Base Robot object
            super().__init__(
                links=links,
                gripper_links=gripper_links,
                name=name,
                manufacturer=manufacturer,
                comment=comment,
                base=base,
                tool=tool,
                gravity=gravity,
                keywords=keywords,
                symbolic=symbolic,
                configs=configs,
                check_jindex=check_jindex,
            )

    # @staticmethod
    # def URDF_read(
    #     file_path, tld=None, xacro_tld=None
    # ) -> Tuple[List[Link], str, str, Union[Path, PurePosixPath]]:
    #     """
    #     Read a URDF file as Links

    #     File should be specified relative to ``RTBDATA/URDF/xacro``

    #     Parameters
    #     ----------
    #     file_path
    #         File path relative to the xacro folder
    #     tld
    #         A custom top-level directory which holds the xacro data,
    #         defaults to None
    #     xacro_tld
    #         A custom top-level within the xacro data,
    #         defaults to None

    #     Returns
    #     -------
    #     links
    #         a list of links
    #     name
    #         the name of the robot
    #     urdf
    #         a string representing the URDF
    #     file_path
    #         a path to the original file

    #     Notes
    #     -----
    #     If ``tld`` is not supplied, filepath pointing to xacro data should
    #     be directly under ``RTBDATA/URDF/xacro`` OR under ``./xacro`` relative
    #     to the model file calling this method. If ``tld`` is supplied, then
    #     ```file_path``` needs to be relative to ``tld``

    #     """

    #     # Get the path to the class that defines the robot
    #     if tld is None:
    #         base_path = rtb_path_to_datafile("xacro")
    #     else:
    #         base_path = PurePosixPath(tld)

    #     # Add on relative path to get to the URDF or xacro file
    #     # base_path = PurePath(classpath).parent.parent / 'URDF' / 'xacro'
    #     file_path = base_path / PurePosixPath(file_path)
    #     _, ext = splitext(file_path)

    #     if ext == ".xacro":
    #         # it's a xacro file, preprocess it
    #         if xacro_tld is not None:
    #             xacro_tld = base_path / PurePosixPath(xacro_tld)
    #         urdf_string = xacro.main(file_path, xacro_tld)
    #         try:
    #             urdf = URDF.loadstr(urdf_string, file_path, base_path)
    #         except BaseException as e:  # pragma nocover
    #             print("error parsing URDF file", file_path)
    #             raise e
    #     else:  # pragma nocover
    #         urdf_string = open(file_path).read()
    #         urdf = URDF.loadstr(urdf_string, file_path, base_path)

    #     if not isinstance(urdf_string, str):  # pragma nocover
    #         raise ValueError("Parsing failed, did not get valid URDF string back")

    #     return urdf.elinks, urdf.name, urdf_string, file_path
    
    # def urdf_load(self, file: str|Path|TextIO, manufacturer: str|None = None, model: str|None = None):
    #     from roboticstoolbox.tools.urdf import URDF
    #     from xacrodoc import XacroDoc
    #     from xacrodoc import packages

    #     # Explicitly map package names to their paths (no ROS / package.xml needed)
    #     import rtbdata
    #     xacro_root = Path(rtbdata.__file__).parent / "xacro"
    #     packages.update_package_cache({
    #         d.name: str(d) for d in xacro_root.iterdir() if d.is_dir()
    #     })


    #     # Compile xacro → URDF string, resolve all mesh file path

    #     if isinstance(file, (str, Path)):
    #         doc = XacroDoc.from_file(xacro_root / file)
    #     else:
    #         doc = XacroDoc.from_string(file.read())

    #     urdf_str = doc.to_urdf_string()

    #     urdf = URDF.loadstr(urdf_str, None)

    #     # links, name, urdf_string, urdf_filepath = self.URDF_read(
    #     #     "trossen_descriptions/urdf/vx300.urdf.xacro"
    #     # )

    #     super().__init__(
    #         urdf.elinks,
    #         name=urdf.name,
    #         manufacturer=manufacturer,
    #         # urdf_string=urdf_string,
    #         # urdf_filepath=urdf_filepath,
    #     )

    @classmethod
    def URDF(cls, file: Any, gripper: Any = None, manufacturer: Any = None) -> Any:
        """Deprecated. Use ``URDFRobot`` as a
        base class, or call ``URDF_read()`` from
        ``roboticstoolbox.models.URDF.URDFRobot`` and construct ``Robot``
        directly."""
        import warnings

        warnings.warn(
            "Robot.URDF() is deprecated. "
            "Subclass roboticstoolbox.models.URDF.URDFRobot, or call "
            "URDF_read() from that module and construct Robot directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from roboticstoolbox.models.URDF.URDFRobot import URDF_file

        elinks, name, _ = URDF_file(file)
        gripper_link = None
        if isinstance(gripper, int):
            gripper_link = elinks[gripper]
        elif isinstance(gripper, str):
            for link in elinks:
                if link.name == gripper:
                    gripper_link = link
                    break
            else:
                raise ValueError(f"no link named '{gripper}'")
        return cls(
            elinks,
            name=name,
            manufacturer=manufacturer or "",
            gripper_links=gripper_link,
        )

    #     # --------------------------------------------------------------------- #
    #     # --------- Utility Methods ------------------------------------------- #
    #     # --------------------------------------------------------------------- #

    #     def showgraph(self, display_graph: bool = True, **kwargs) -> Union[None, str]:
    #         """
    #         Display a link transform graph in browser

    #         ``robot.showgraph()`` displays a graph of the robot's link frames
    #         and the ETS between them.  It uses GraphViz dot.

    #         The nodes are:
    #             - Base is shown as a grey square. This is the world frame origin,
    #               but can be changed using the ``base`` attribute of the robot.
    #             - Link frames are indicated by circles
    #             - ETS transforms are indicated by rounded boxes

    #         The edges are:
    #             - an arrow if ``jtype`` is False or the joint is fixed
    #             - an arrow with a round head if ``jtype`` is True and the joint is
    #               revolute
    #             - an arrow with a box head if ``jtype`` is True and the joint is
    #               prismatic

    #         Edge labels or nodes in blue have a fixed transformation to the
    #         preceding link.

    #         Parameters
    #         ----------
    #         display_graph
    #             Open the graph in a browser if True. Otherwise will return the
    #             file path
    #         etsbox
    #             Put the link ETS in a box, otherwise an edge label
    #         jtype
    #             Arrowhead to node indicates revolute or prismatic type
    #         static
    #             Show static joints in blue and bold

    #         Examples
    #         --------
    #         >>> import roboticstoolbox as rtb
    #         >>> panda = rtb.models.URDF.Panda()
    #         >>> panda.showgraph()

    #         .. image:: ../figs/panda-graph.svg
    #             :width: 600

    #         See Also
    #         --------
    #         :func:`dotfile`

    #         """

    #         # Lazy import
    #         import tempfile
    #         import subprocess
    #         import webbrowser

    #         # create the temporary dotfile
    #         dotfile = tempfile.TemporaryFile(mode="w")
    #         self.dotfile(dotfile, **kwargs)

    #         # rewind the dot file, create PDF file in the filesystem, run dot
    #         dotfile.seek(0)
    #         pdffile = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    #         subprocess.run("dot -Tpdf", shell=True, stdin=dotfile, stdout=pdffile)

    #         # open the PDF file in browser (hopefully portable), then cleanup
    #         if display_graph:  # pragma nocover
    #             webbrowser.open(f"file://{pdffile.name}")
    #         else:
    #             return pdffile.name

    #     def dotfile(
    #         self,
    #         filename: Union[str, IO[str]],
    #         etsbox: bool = False,
    #         ets: L["full", "brief"] = "full",
    #         jtype: bool = False,
    #         static: bool = True,
    #     ):
    #         """
    #         Write a link transform graph as a GraphViz dot file

    #         The file can be processed using dot:
    #             % dot -Tpng -o out.png dotfile.dot

    #         The nodes are:
    #             - Base is shown as a grey square.  This is the world frame origin,
    #               but can be changed using the ``base`` attribute of the robot.
    #             - Link frames are indicated by circles
    #             - ETS transforms are indicated by rounded boxes

    #         The edges are:
    #             - an arrow if ``jtype`` is False or the joint is fixed
    #             - an arrow with a round head if ``jtype`` is True and the joint is
    #               revolute
    #             - an arrow with a box head if ``jtype`` is True and the joint is
    #               prismatic

    #         Edge labels or nodes in blue have a fixed transformation to the
    #         preceding link.

    #         Note
    #         ----
    #         If ``filename`` is a file object then the file will *not*
    #             be closed after the GraphViz model is written.

    #         Parameters
    #         ----------
    #         file
    #             Name of file to write to
    #         etsbox
    #             Put the link ETS in a box, otherwise an edge label
    #         ets
    #             Display the full ets with "full" or a brief version with "brief"
    #         jtype
    #             Arrowhead to node indicates revolute or prismatic type
    #         static
    #             Show static joints in blue and bold

    #         See Also
    #         --------
    #         :func:`showgraph`

    #         """

    #         if isinstance(filename, str):
    #             file = open(filename, "w")
    #         else:
    #             file = filename

    #         header = r"""digraph G {
    # graph [rankdir=LR];
    # """

    #         def draw_edge(link, etsbox, jtype, static):
    #             # draw the edge
    #             if jtype:
    #                 if link.isprismatic:
    #                     edge_options = 'arrowhead="box", arrowtail="inv", dir="both"'
    #                 elif link.isrevolute:
    #                     edge_options = 'arrowhead="dot", arrowtail="inv", dir="both"'
    #                 else:
    #                     edge_options = 'arrowhead="normal"'
    #             else:
    #                 edge_options = 'arrowhead="normal"'

    #             if link.parent is None:
    #                 parent = "BASE"
    #             else:
    #                 parent = link.parent.name

    #             if etsbox:
    #                 # put the ets fragment in a box
    #                 if not link.isjoint and static:
    #                     node_options = ', fontcolor="blue"'
    #                 else:
    #                     node_options = ""

    #                 try:
    #                     file.write(
    #                         '  {}_ets [shape=box, style=rounded, label="{}"{}];\n'.format(
    #                             link.name,
    #                             link.ets.__str__(q=f"q{link.jindex}"),
    #                             node_options,
    #                         )
    #                     )
    #                 except UnicodeEncodeError:  # pragma nocover
    #                     file.write(
    #                         '  {}_ets [shape=box, style=rounded, label="{}"{}];\n'.format(
    #                             link.name,
    #                             link.ets.__str__(q=f"q{link.jindex}")
    #                             .encode("ascii", "ignore")
    #                             .decode("ascii"),
    #                             node_options,
    #                         )
    #                     )

    #                 file.write("  {} -> {}_ets;\n".format(parent, link.name))
    #                 file.write(
    #                     "  {}_ets -> {} [{}];\n".format(link.name, link.name, edge_options)
    #                 )
    #             else:
    #                 # put the ets fragment as an edge label
    #                 if not link.isjoint and static:
    #                     edge_options += 'fontcolor="blue"'
    #                 if ets == "full":
    #                     estr = link.ets.__str__(q=f"q{link.jindex}")
    #                 elif ets == "brief":
    #                     if link.jindex is None:
    #                         estr = ""
    #                     else:
    #                         estr = f"...q{link.jindex}"
    #                 else:
    #                     return
    #                 try:
    #                     file.write(
    #                         '  {} -> {} [label="{}", {}];\n'.format(
    #                             parent,
    #                             link.name,
    #                             estr,
    #                             edge_options,
    #                         )
    #                     )
    #                 except UnicodeEncodeError:  # pragma nocover
    #                     file.write(
    #                         '  {} -> {} [label="{}", {}];\n'.format(
    #                             parent,
    #                             link.name,
    #                             estr.encode("ascii", "ignore").decode("ascii"),
    #                             edge_options,
    #                         )
    #                     )

    #         file.write(header)

    #         # add the base link
    #         file.write("  BASE [shape=square, style=filled, fillcolor=gray]\n")

    #         # add the links
    #         for link in self:
    #             # draw the link frame node (circle) or ee node (doublecircle)
    #             if link in self.ee_links:
    #                 # end-effector
    #                 node_options = 'shape="doublecircle", color="blue", fontcolor="blue"'
    #             else:
    #                 node_options = 'shape="circle"'

    #             file.write("  {} [{}];\n".format(link.name, node_options))

    #             draw_edge(link, etsbox, jtype, static)

    #         for gripper in self.grippers:
    #             for link in gripper.links:
    #                 file.write("  {} [shape=cds];\n".format(link.name))
    #                 draw_edge(link, etsbox, jtype, static)

    #         file.write("}\n")

    #         if isinstance(filename, str):
    #             file.close()

    # -------------------------------------------------------------------------- #
    # Display and export for Swift
    # -------------------------------------------------------------------------- #

    def _to_dict(self, robot_alpha: float = 1.0, collision_alpha: float = 0.0) -> Any:
        ob = []

        for link in self.links:
            if robot_alpha > 0:
                for gi in link.geometry:
                    gi.opacity = robot_alpha
                    ob.append(gi.to_dict())
            if collision_alpha > 0:
                for gi in link.collision:
                    gi.opacity = collision_alpha
                    ob.append(gi.to_dict())

        # Do the grippers now
        for gripper in self.grippers:
            for link in gripper.links:
                if robot_alpha > 0:
                    for gi in link.geometry:
                        gi.opacity = robot_alpha
                        ob.append(gi.to_dict())
                if collision_alpha > 0:
                    for gi in link.collision:
                        gi.opacity = collision_alpha
                        ob.append(gi.to_dict())

        # for o in ob:
        #     print(o)

        return ob

    def _fk_dict(self, robot_alpha: float = 1.0, collision_alpha: float = 0.0) -> Any:
        ob = []

        # Do the robot
        for link in self.links:
            if robot_alpha > 0:
                for gi in link.geometry:
                    ob.append(gi.fk_dict())
            if collision_alpha > 0:
                for gi in link.collision:
                    ob.append(gi.fk_dict())

        # Do the grippers now
        for gripper in self.grippers:
            for link in gripper.links:
                if robot_alpha > 0:
                    for gi in link.geometry:
                        ob.append(gi.fk_dict())
                if collision_alpha > 0:
                    for gi in link.collision:
                        ob.append(gi.fk_dict())

        return ob

    # -------------------------------------------------------------------------- #
    # Information about the robot
    # -------------------------------------------------------------------------- #

    @property
    def reach(self) -> float:
        r"""
        Reach of the robot

        :returns: Maximum reach of the robot
        :rtype: float

        A conservative estimate of the reach of the robot. It is computed as
        the sum of the translation lengths along the longest branch, including
        compound transforms. Base and tool transforms are not included.

        Computed on the first access. If kinematic parameters
        subsequently change this will not be reflected.

        .. rubric:: Notes

        - Probably an overestimate of reach
        - For a prismatic joint, bounds the displacement over ``qlim``,
          including its offset and flip. Without limits, only the fixed
          offset contributes; unbounded joint travel cannot be estimated.

        .. versionchanged:: 1.6.0
            Translation lengths are counted by magnitude, and the travel of a prismatic
            joint accounts for its limits, offset and flip, so the estimate is a safe upper
            bound.  A negative offset used to reduce it, and only the upper joint limit was
            used.  The reach is used only to set the limits of robot plots, which may
            therefore change slightly.
        """

        # TODO
        # This should be a start, end method and compute the reach based on the
        # given ets. Then use an lru_cache to speed up return

        if self._reach is None:
            d_all: list[float] = []
            for link in self.ee_links:
                d: float = 0
                while True:
                    for et in link.ets:
                        if et.istranslation:
                            if et.isjoint:
                                # the length of a prismatic joint depends on the
                                # joint limits.  They might be set in the ET
                                # or in the Link depending on how the robot
                                # was constructed
                                qlim = link.qlim if link.qlim is not None else et.qlim
                                if qlim is not None:
                                    travel = -qlim if et.isflip else qlim
                                    d += max(abs(travel + et.offset))
                                else:
                                    d += abs(cast(float, et.offset))
                            else:
                                d += abs(cast(float, et.param))
                        elif not et.iselementary:
                            d += float(np.linalg.norm(et.A()[:-1, -1]))
                    link = link.parent  # type: ignore[assignment]
                    if link is None or isinstance(link, str):
                        d_all.append(d)
                        break

            self._reach = max(d_all)
        return self._reach

    # -------------------------------------------------------------------------- #
    # Forward kinematics
    # -------------------------------------------------------------------------- #

    def fkine_all(self, q: ArrayLike) -> SE3:
        """
        Compute the pose of every link frame

        :param q: The joint configuration
        :returns: Pose of all links

        ``T = robot.fkine_all(q)`` is  an SE3 instance with ``robot.nlinks +
        1`` values:

        - ``T[0]`` is the base transform
        - ``T[i]`` is the pose of link whose ``number`` is ``i``

        .. rubric:: References

        - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
          Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).

        """

        q = getvector(q)

        Tbase = SE3(self.base)  # add base, also sets the type

        linkframes = Tbase.__class__.Alloc(self.nlinks + 1)
        linkframes[0] = Tbase

        # A link's jindex may be scoped to a gripper's own separate .q state
        # (grippers keep independent joint state -- see fkine_geometry()'s
        # docstring) rather than this method's q parameter -- e.g. Panda's
        # two finger joints both have jindex 0/1, coincidentally valid
        # indices into the 7-element arm q too, but the wrong array
        # entirely. fkine_all()'s own contract is "pose of every link
        # frame" (see docstring) -- fulfilling that for real means sourcing
        # each gripper joint's value from its owning gripper automatically,
        # not leaving those slots uncomputed and pushing gripper-awareness
        # onto every caller (plotting, geometry, ...) instead.
        gripper_q_source = {
            link: gripper.q
            for gripper in self.grippers
            for link in gripper.links
            if link.isjoint
        }

        def recurse(Tall: Any, Tparent: Any, q: Any, link: Any) -> None:
            # if joint??
            T = Tparent
            while True:
                qsrc = gripper_q_source.get(link, q)
                T *= SE3(link.A(qsrc[link.jindex]))

                Tall[link.number] = T

                if link.nchildren == 0:
                    # no children
                    return
                elif link.nchildren == 1:
                    # one child -- keep going regardless of whether this
                    # link is registered in self.ee_links. A link can be the
                    # *nominal* kinematic end-effector for fkine()'s default
                    # target and still have real children beyond it (e.g. a
                    # gripper's mounting link past the arm's nominal wrist/
                    # flange link) -- stopping here left those children's
                    # slots at the Alloc() default (identity), silently
                    # wrong rather than computed. Confirmed via a real
                    # Panda: panda_link8 is in ee_links, has child
                    # panda_hand, which fkine_all() used to leave at the
                    # origin regardless of the robot's actual pose.
                    link = link.children[0]
                    continue
                else:
                    # multiple children
                    for child in link.children:
                        recurse(Tall, T, q, child)
                    return

        recurse(linkframes, Tbase, q, self.links[0])

        return linkframes

    def fkine_geometry(
        self, q: ArrayLike, robot_alpha: float = 1.0, collision_alpha: float = 0.0
    ) -> list[SE3]:
        """
        Compute the world-frame pose of every rendered geometry part

        :param q: the joint configuration of the main kinematic chain
        :param robot_alpha: include visual geometry if > 0, matches
            ``_to_dict``/``_fk_dict``'s own gating
        :param collision_alpha: include collision geometry if > 0
        :returns: one pose per geometry part, in the same order as
            ``_to_dict()``/``_fk_dict()``
        :rtype: list of SE3

        Pure with respect to ``q`` -- computed directly via
        :meth:`fkine_all` and each geometry's fixed local offset
        (``geom._T``, spatialgeometry's ``SceneNode``), not via
        ``SceneNode._propogate_scene_tree()``'s cached/mutated world
        transform. Intended for consumers (e.g. a Swift animation loop)
        that want link/geometry poses without needing a robot to carry
        live scene-graph state.

        Gripper geometry is included, using each gripper's own current
        ``.q`` (grippers keep their own separate joint state -- not a
        parameter of this method, and not yet part of the pure-`q`
        computation this method provides for the main chain).
        """
        linkframes = self.fkine_all(q)

        poses: list[SE3] = []

        for link in self.links:
            if robot_alpha > 0:
                for gi in link.geometry:
                    poses.append(linkframes[link.number] * SE3(gi._T, check=False))
            if collision_alpha > 0:
                for gi in link.collision:
                    poses.append(linkframes[link.number] * SE3(gi._T, check=False))

        for gripper in self.grippers:
            for link in gripper.links:
                T_link = linkframes[link.number]
                if robot_alpha > 0:
                    for gi in link.geometry:
                        poses.append(T_link * SE3(gi._T, check=False))
                if collision_alpha > 0:
                    for gi in link.collision:
                        poses.append(T_link * SE3(gi._T, check=False))

        return poses

    # -------------------------------------------------------------------------- #
    # Jacobians and manipulability
    # -------------------------------------------------------------------------- #

    @overload
    def jacob0_dot(
        self,
        q: ArrayLike,
        qd: ArrayLike,
        J0: None = None,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] | None = None,
    ) -> NDArray:  # pragma no cover
        ...

    @overload
    def jacob0_dot(
        self,
        q: None,
        qd: ArrayLike,
        J0: NDArray = ...,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] | None = None,
    ) -> NDArray:  # pragma no cover
        ...

    def jacob0_dot(
        self,
        q: Any,
        qd: ArrayLike,
        J0: Any = None,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] | None = None,
    ) -> Any:
        r"""
        Time derivative of manipulator Jacobian in frame {0}

        :param q: The joint configuration of the robot. Must be provided if
            ``representation`` is specified; may be omitted if ``J0`` is
            provided and ``representation`` is not.
        :type q: ArrayLike(n), optional
        :param qd: The joint velocity of the robot
        :type qd: ArrayLike(n)
        :param J0: Jacobian in {0} frame. Ignored if ``representation`` is
            specified; may be provided to save computation if
            ``representation`` is not specified.
        :type J0: ndarray(6,n), optional
        :param representation: Angular representation for analytical Jacobian
            ('rpy/xyz', 'rpy/zyx', 'eul', or 'exp')
        :type representation: str, optional
        :returns: The time derivative of the manipulator Jacobian
        :rtype: ndarray(6,n)

        ``robot.jacob0_dot(q, qd)`` computes the rate of change of the
        manipulator Jacobian elements

        .. math::

            \dmat{J} = \frac{d \mat{J}}{d \vec{q}} \frac{d \vec{q}}{dt}

        where the first term is the rank-3 Hessian.

        If ``J0`` is already calculated for the joint
        coordinates ``q`` it can be passed in to save computation time.

        For the geometric Jacobian (``representation=None``), it is computed
        analytically as the mode-3 product of the Hessian tensor and the joint
        velocity vector:

        .. math::

            \dmat{J}_0 = \mathcal{H}_0 \times_3 \dot{\vec{q}}

        The derivative of an analytical Jacobian can be obtained by setting
        ``representation`` as

        .. list-table::
           :header-rows: 1

           * - ``representation``
             - Rotational representation
           * - ``'rpy/xyz'``
             - RPY angular rates in XYZ order
           * - ``'rpy/zyx'``
             - RPY angular rates in ZYX order
           * - ``'eul'``
             - Euler angular rates in ZYZ order
           * - ``'exp'``
             - exponential coordinate rates

        When ``representation`` is specified, the Hessian of the analytical
        Jacobian is evaluated numerically using finite differences via
        :func:`spatialmath.base.numhess` and contracted with ``qd``. This is
        an approximate, numerical calculation and is slower than the closed-form
        geometric Jacobian derivative.

        .. list-table:: Parameter interaction between ``representation``, ``q``, and ``J0``
           :header-rows: 1

           * - ``representation``
             - ``q``
             - ``J0``
             - Behavior
           * - Omitted / ``None``
             - Provided
             - Omitted / ``None``
             - Geometric Jacobian: computes :math:`\mat{J}_0` and Hessian :math:`\mathcal{H}_0` from ``q``, then :math:`\dmat{J}_0 = \mathcal{H}_0 \times_3 \dot{\vec{q}}`.
           * - Omitted / ``None``
             - Omitted (or ``None``)
             - Provided
             - Geometric Jacobian: reuses precomputed ``J0`` to compute Hessian :math:`\mathcal{H}_0`, then :math:`\dmat{J}_0 = \mathcal{H}_0 \times_3 \dot{\vec{q}}`.
           * - Specified (e.g. ``'rpy/xyz'``)
             - Provided
             - Ignored
             - Analytical Jacobian: evaluates numerical Hessian via :func:`spatialmath.base.numhess` at ``q`` and contracts with ``qd``.
           * - Specified (e.g. ``'rpy/xyz'``)
             - Omitted (or ``None``)
             - Any
             - Raises :class:`ValueError` (``q`` is required to evaluate the analytical Jacobian).

        .. rubric:: References

        - Kinematic Derivatives using the Elementary Transform
          Sequence, J. Haviland and P. Corke

        .. seealso:: :func:`jacob0`, ``hessian0``

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> q = robot.qn
            >>> qd = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3]
            >>> j0_dot = robot.jacob0_dot(q, qd)
            >>> j0_dot.shape
            (6, 6)
            >>> # If J0 is already computed, it can be passed in directly:
            >>> J0 = robot.jacob0(q)
            >>> j0_dot_fast = robot.jacob0_dot(None, qd, J0=J0)
            >>> import numpy as np
            >>> np.allclose(j0_dot, j0_dot_fast)
            True

        """

        qd = np.array(qd)

        if representation is None:
            if J0 is None:
                J0 = self.jacob0(q)
            H = self.hessian0(q, J0=J0)

        else:
            if q is None:
                raise ValueError("q must be provided when representation is specified")

            # Numerical Hessian of the analytical Jacobian
            H = smb.numhess(
                lambda q: self.jacob0_analytical(q, representation=representation), q
            )

        return np.tensordot(H, qd, (0, 0))

    @overload
    def jacobm(
        self,
        q: ArrayLike = ...,
        J: None = None,
        H: None = None,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        axes: L["all", "trans", "rot"] | list[bool] = "all",
    ) -> NDArray:  # pragma no cover
        ...

    @overload
    def jacobm(
        self,
        q: None = None,
        J: NDArray = ...,
        H: NDArray = ...,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        axes: L["all", "trans", "rot"] | list[bool] = "all",
    ) -> NDArray:  # pragma no cover
        ...

    def jacobm(
        self,
        q: Any = None,
        J: Any = None,
        H: Any = None,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        axes: L["all", "trans", "rot"] | list[bool] = "all",
    ) -> NDArray:
        r"""
        The manipulability Jacobian

        :param q: The joint angles/configuration of the robot (Optional,
            if not supplied will use the stored q values).
        :param J: The manipulator Jacobian in any frame
        :param H: The manipulator Hessian in any frame
        :param end: the final link or Gripper which the Hessian represents
        :param start: the first link which the Hessian represents
        :returns: The manipulability Jacobian

        This measure relates the rate of change of the manipulability to the
        joint velocities of the robot. One of J or q is required. Supply J
        and H if already calculated to save computation time.

        Yoshikawa's manipulability measure

        .. math::

            m(\vec{q}) = \sqrt{\mat{J}(\vec{q}) \mat{J}(\vec{q})^T}

        This method returns its Jacobian with respect to configuration

        .. math::

            \frac{\partial m(\vec{q})}{\partial \vec{q}}

        .. rubric:: References

        - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
          Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).
        - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part II:
          Acceleration and Advanced Applications." arXiv preprint arXiv:2207.01794 (2022).

        """

        end, start, _ = self._get_limit_links(end, start)

        #
        if not isinstance(axes, list):
            if axes.startswith("all"):
                axes = [True, True, True, True, True, True]
            elif axes.startswith("trans"):
                axes = [True, True, True, False, False, False]
            elif axes.startswith("rot"):
                axes = [False, False, False, True, True, True]
            else:
                raise ValueError("axes must be all, trans or rot")

        if J is None:
            if q is None:
                q = np.copy(self.q)
            else:
                q = getvector(q, self.n)

            J = self.jacob0(q, start=start, end=end)
        else:
            verifymatrix(J, (6, self.n))

        n = J.shape[1]

        if H is None:
            H = self.hessian0(J0=J, start=start, end=end)
        # else:
        #     verifymatrix(H, (6, self.n, self.n))
        elif not isinstance(H, np.ndarray):
            raise TypeError("Hessian must be numpy array of shape 6xnxn")
        elif H.shape != (6, self.n, self.n):
            raise ValueError("Hessian must be numpy array of shape 6xnxn")

        manipulability = self.manipulability(
            q,
            J=J,
            start=start,
            end=end,
            axes=axes,
        )

        J = J[axes, :]
        H = H[:, axes, :]

        b = np.linalg.inv(J @ np.transpose(J))
        Jm = np.zeros((n, 1))

        for i in range(n):
            c = J @ np.transpose(H[i, :, :])
            Jm[i, 0] = manipulability * np.transpose(c.flatten("F")) @ b.flatten("F")

        return Jm

    @overload
    def manipulability(
        self,
        q: ArrayLike = ...,
        J: None = None,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        method: L[
            "yoshikawa", "asada", "minsingular", "invcondition"
        ] = "yoshikawa",
        axes: L["all", "trans", "rot"] | list[bool] = "all",
        **kwargs: Any,
    ) -> float | NDArray:  # pragma nocover
        ...

    @overload
    def manipulability(
        self,
        q: None = None,
        J: NDArray = ...,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        method: L[
            "yoshikawa", "asada", "minsingular", "invcondition"
        ] = "yoshikawa",
        axes: L["all", "trans", "rot"] | list[bool] = "all",
        **kwargs: Any,
    ) -> float | NDArray:  # pragma nocover
        ...

    def manipulability(
        self,
        q: Any = None,
        J: Any = None,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        method: L["yoshikawa", "asada", "minsingular", "invcondition"] = "yoshikawa",
        axes: L["all", "trans", "rot"] | list[bool] = "all",
        **kwargs: Any,
    ) -> Any:
        """
        Manipulability measure

        :param q: Joint coordinates, one of J or q required
        :param J: Jacobian in base frame if already computed, one of J or q required
        :param method: method to use, "yoshikawa" (default), "invcondition",
            "minsingular"  or "asada"
        :param axes: Task space axes to consider: "all" [default], "trans", or "rot"
        :returns: manipulability index

        ``manipulability(q)`` is the scalar manipulability index
        for the robot at the joint configuration ``q``.  It indicates
        dexterity, that is, how well conditioned the robot is for motion
        with respect to the 6 degrees of Cartesian motion.  The values is
        zero if the robot is at a singularity.

        Various measures are supported:

        - ``"yoshikawa"`` -- volume of the velocity ellipsoid, *distance*
          from singularity [Yoshikawa85]_
        - ``"invcondition"`` -- inverse condition number of Jacobian,
          isotropy of the velocity ellipsoid [Klein87]_
        - ``"minsingular"`` -- minimum singular value of the Jacobian,
          *distance* from singularity [Klein87]_
        - ``"asada"`` -- isotropy of the task-space acceleration ellipsoid
          which is a function of the Cartesian inertia matrix which depends
          on the inertial parameters [Asada83]_

        **Trajectory operation**:

        If ``q`` is a matrix (m,n) then the result (m,) is a vector of
        manipulability indices for each joint configuration specified by a row
        of ``q``.

        .. rubric:: Notes

        - Invokes the ``jacob0`` method of the robot if ``J`` is not passed
        - The "all" option includes rotational and translational
            dexterity, but this involves adding different units. It can be
            more useful to look at the translational and rotational
            manipulability separately.
        - Examples in the RVC book (1st edition) can be replicated by
            using the "all" option
        - Asada's measure requires inertial a robot model with inertial
            parameters.

        .. rubric:: References

        .. [Yoshikawa85] Manipulability of Robotic Mechanisms. Yoshikawa T.,
                The International Journal of Robotics Research.
                1985;4(2):3-9. doi:10.1177/027836498500400201
        .. [Asada83] A geometrical representation of manipulator dynamics and
                its application to arm design, H. Asada,
                Journal of Dynamic Systems, Measurement, and Control,
                vol. 105, p. 131, 1983.
        .. [Klein87] Dexterity Measures for the Design and Control of
                Kinematically Redundant Manipulators. Klein CA, Blaho BE.
                The International Journal of Robotics Research.
                1987;6(2):72-83. doi:10.1177/027836498700600206

        - Robotics, Vision & Control, Chap 8, P. Corke, Springer 2011.

        .. versionchanged:: 1.0.3
            Removed 'both' option for axes, added a custom list option.

        .. versionchanged:: 1.6.0
            ``start`` and ``end`` were swapped, so a ``start`` other than the base
            link gave a manipulability of zero.

        """

        ets = self.ets(start, end)

        axes_list: list[bool] = []

        if isinstance(axes, list):
            axes_list = axes
        elif axes == "all":
            axes_list = [True, True, True, True, True, True]
        elif axes.startswith("trans"):
            axes_list = [True, True, True, False, False, False]
        elif axes.startswith("rot"):
            axes_list = [False, False, False, True, True, True]
        elif axes == "both":
            return (
                self.manipulability(
                    q=q, J=J, end=end, start=start, method=method, axes="trans"
                ),
                self.manipulability(
                    q=q, J=J, end=end, start=start, method=method, axes="rot"
                ),
            )
        else:
            raise ValueError("axes must be all, trans, rot or both")

        def yoshikawa(robot: Any, J: Any, q: Any, axes_list: Any) -> Any:
            J = J[axes_list, :]
            if J.shape[0] == J.shape[1]:
                # simplified case for square matrix
                return abs(np.linalg.det(J))
            else:
                m2 = np.linalg.det(J @ J.T)
                return np.sqrt(abs(m2))

        def condition(robot: Any, J: Any, q: Any, axes_list: Any) -> Any:
            J = J[axes_list, :]

            # return 1/cond(J)
            return 1 / np.linalg.cond(J)

        def minsingular(robot: Any, J: Any, q: Any, axes_list: Any) -> Any:
            J = J[axes_list, :]
            s = np.linalg.svd(J, compute_uv=False)

            # return last/smallest singular value of J
            return s[-1]

        def asada(robot: Any, J: Any, q: Any, axes_list: Any) -> Any:
            # dof = np.sum(axes_list)
            if np.linalg.matrix_rank(J) < 6:
                return 0
            Ji = np.linalg.pinv(J)
            Mx = Ji.T @ robot.inertia(q) @ Ji
            d = np.where(axes_list)[0]
            Mx = Mx[d]
            Mx = Mx[:, d.tolist()]
            # Mx = J^+T M J^+ is symmetric (and positive semi-definite) in theory,
            # but floating point rounding leaves it symmetric to only ~1e-16.
            # np.linalg.eig makes no use of the symmetry, and for a matrix that is
            # not exactly symmetric it can return a complex array (tiny imaginary
            # parts) which then raises a ComplexWarning when the ratio is stored
            # as a float.  Symmetrising and using eigvalsh guarantees real
            # eigenvalues, and is also faster and more accurate for this case.
            e = np.linalg.eigvalsh((Mx + Mx.T) / 2)
            return np.min(e) / np.max(e)

        # choose the handler function
        if method.lower().startswith("yoshi"):
            mfunc = yoshikawa
        elif method.lower().startswith("invc"):
            mfunc = condition
        elif method.lower().startswith("mins"):
            mfunc = minsingular
        elif method.lower().startswith("asa"):
            mfunc = asada
        else:
            raise ValueError("Invalid method chosen")

        # Calculate manipulability based on supplied Jacobian
        w: Any
        if J is not None:
            w = [mfunc(self, J, q, axes_list)]

        # Otherwise use the q vector/matrix
        else:
            if q is None:
                raise ValueError("Either J or q must be supplied")

            q = np.array(getmatrix(q, (None, self.n)))
            w = np.zeros(q.shape[0])

            for k, qk in enumerate(q):
                Jk = ets.jacob0(qk)
                w[k] = mfunc(self, Jk, qk, axes_list)

        if len(w) == 1:
            return w[0]
        else:
            return w

    # -------------------------------------------------------------------------- #
    # Trajectories
    # -------------------------------------------------------------------------- #

    def jtraj(
        self,
        q0: ArrayLike,
        qf: ArrayLike,
        t: ArrayLike | int,
        qd0: ArrayLike | None = None,
        qd1: ArrayLike | None = None,
    ) -> Any:
        """
        Joint-space trajectory between two joint configurations

        :param q0: initial joint coordinates
        :param qf: final joint coordinates
        :param t: time vector or number of steps
        :param qd0: initial joint velocity, defaults to zero
        :param qd1: final joint velocity, defaults to zero
        :raises TypeError: if ``q0`` or ``qf`` is an :class:`SE3`
        :returns: trajectory

        ``traj = robot.jtraj(q0, qf, t)`` is a trajectory object whose
        attribute ``traj.q`` is a row-wise joint-space trajectory, a quintic
        polynomial in time from ``q0`` to ``qf``.  It is the method form of
        :func:`~roboticstoolbox.tools.trajectory.jtraj`.

        .. deprecated:: 1.5.0
            Passing :class:`SE3` poses for ``q0`` or ``qf`` is deprecated and now
            raises ``TypeError``.  The poses were converted to joint coordinates
            by inverse kinematics, which is never simple: which solution is chosen
            depends on the solver and its starting point, and it can fail.  Do
            that explicitly, so you control and can check it::

                q0 = robot.ikine_LM(T0, q0=robot.qr).q
                qf = robot.ikine_LM(Tf, q0=q0).q
                traj = robot.jtraj(q0, qf, t)

            For a Cartesian trajectory see
            :func:`~roboticstoolbox.tools.trajectory.ctraj`.

        .. versionchanged:: 1.5.0
            The arguments are joint coordinates only, they were named ``T1`` and
            ``T2`` and could be poses.  The ``**kwargs`` that were passed to the
            inverse kinematics method are gone.
        """

        if isinstance(q0, SE3) or isinstance(qf, SE3):
            raise TypeError(
                "jtraj no longer accepts SE3 poses, this was deprecated in 1.5.0. "
                "Solve the inverse kinematics explicitly and pass joint "
                "coordinates, e.g. robot.jtraj(robot.ikine_LM(T0).q, "
                "robot.ikine_LM(Tf).q, t)"
            )

        return rtb.jtraj(q0, qf, t, qd0=qd0, qd1=qd1)

    # -------------------------------------------------------------------------- #
    # Collision checking
    # -------------------------------------------------------------------------- #

    def closest_point(
        self, q: ArrayLike, shape: Shape, inf_dist: float = 1.0, skip: bool = False
    ) -> tuple[float | None, NDArray | None, NDArray | None]:
        """
        Find the closest point between robot and shape

        :param shape: The shape to compare distance to
        :param inf_dist: The minimum distance within which to consider the shape
        :param skip: Skip setting all shape transforms based on q, use this
            option if using this method in conjunction with Swift to save time
        :returns: tuple of (distance, point on robot, point on shape)

        ``closest_point(shape, inf_dist)`` returns the minimum euclidean
        distance between this robot and shape, provided it is less than
        inf_dist. It will also return the points on self and shape in the
        world frame which connect the line of length distance between the
        shapes. If the distance is negative then the shapes are collided.

        Includes collision geometry on all grippers, using each gripper's
        own current joint configuration.

        .. versionchanged:: 1.6.0
            Collision geometry on the grippers is included.  Only the arm links were
            considered, so the distance could be too large when a gripper was the nearest
            part of the robot.  :meth:`iscollided` is unchanged.
        """

        if not skip:
            self._update_link_tf(q)
            self.update()
            shape.update()

        d: float | None = 10000
        p1 = None
        p2 = None

        links = [*self.links, *(link for g in self.grippers for link in g.links)]
        for link in links:
            td, tp1, tp2 = link.closest_point(shape, inf_dist, skip=True)

            if td is not None and d is not None and td < d:
                d = td
                p1 = tp1
                p2 = tp2

        if d == 10000:
            d = None

        return d, p1, p2

    def isselfcollided(self, q: ArrayLike | None = None, skip: bool = False) -> bool:
        """
        Check for collisions between non-adjacent links of this robot

        :param q: joint configuration, defaults to the robot's current ``q``
        :type q: array_like(n)
        :param skip: use the existing world transforms instead of updating them
            from ``q``, defaults to False
        :returns: True if any non-adjacent link pair is in collision
        :raises ValueError: the model has no collision geometry, or ``q`` is
            not a single finite joint configuration

        Checks the collision geometry of the robot and all its grippers.
        Shapes attached to the same link, neighbouring links, and links in
        the same gripper are not tested against each other. Links without
        collision geometry are transparent when determining neighbours: a
        link's nearest ancestor with collision geometry is its neighbour.
        Links in separate branches are tested, including siblings outside a
        shared gripper and links belonging to different grippers.
        Touching counts as a collision, as in :meth:`iscollided`.

        Each gripper uses its own current joint configuration. The robot's
        stored joint configuration is not changed. With ``skip=True``, ``q``
        is ignored and the caller must have updated all world transforms.

        Collision checking requires the optional ``coal`` dependency. A model
        with only visual geometry cannot be checked; collision geometry must
        be supplied explicitly. Only pairs with geometry are checked, so a
        False result does not establish clearance for links without geometry.

        :seealso: :meth:`iscollided` :meth:`closest_point`
        """

        def collision_shapes(node: SceneNode) -> list[CollisionShape]:
            # Groups may be nested or empty; only concrete collision shapes
            # provide geometry that the collision engine can test.
            if isinstance(node, CollisionShape) and not isinstance(
                node, CollisionShapeGroup
            ):
                return [node]
            return [
                shape
                for child in node.scene_children
                for shape in collision_shapes(child)
            ]

        # Gripper links are stored separately from the main kinematic chain.
        links = [*self.links, *(link for g in self.grippers for link in g.links)]
        geometries = [(link, collision_shapes(link.collision)) for link in links]
        geometries = [(link, shapes) for link, shapes in geometries if shapes]
        if not geometries:
            raise ValueError(f"Robot {self.name!r} has no collision geometry")

        if not skip:
            configuration = self.q if q is None else getvector(q, self.n)
            if configuration.ndim != 1 or not np.all(np.isfinite(configuration)):
                raise ValueError("q must be a single finite joint configuration")
            # FK works with both the compiled extension and the Python facade.
            # Set local link poses through the public scene API, then let
            # spatialgeometry update world poses and collision orientations.
            frames = self.fkine_all(configuration)
            for link in links:
                parent = frames[link.parent.number] if link.parent else self.base
                link.T = parent.inv() * frames[link.number]
            self.update()

        # Empty spacer links do not separate neighbouring collision bodies,
        # for example Panda's link7 -> link8 (no geometry) -> hand.
        collision_links = {link for link, _ in geometries}
        neighbours = {}
        for link, _ in geometries:
            ancestor = link.parent
            while ancestor is not None and ancestor not in collision_links:
                ancestor = ancestor.parent
            neighbours[link] = ancestor
        grippers = {link: g for g in self.grippers for link in g.links}

        for i, (link, shapes) in enumerate(geometries):
            # Visit each unordered pair once. Adjacency is determined by the
            # link tree, since consecutive list entries can belong to branches.
            for other, other_shapes in geometries[i + 1 :]:
                if neighbours[link] is other or neighbours[other] is link:
                    continue
                # Finger contact is normal within a gripper; collisions with
                # the arm or another gripper must still be checked.
                if link in grippers and grippers[link] is grippers.get(other):
                    continue
                for shape in shapes:
                    for other_shape in other_shapes:
                        if shape.iscollided(other_shape):
                            return True
        return False

    def iscollided(
        self, q: ArrayLike | None, shape: Shape | Robot, skip: bool = False
    ) -> bool:
        """
        Check if the robot is in collision with a shape

        :param q: joint configuration, or None for the current configuration
        :param shape: the external shape to check, or this robot itself for
            self-collision checking
        :param skip: Skip setting all shape transforms based on q, use this
            option if using this method in conjunction with Swift to save time
        :returns: True if shapes have collided

        ``robot.iscollided(q, shape)`` checks for collision with an external
        shape. ``robot.iscollided(q, robot)`` calls :meth:`isselfcollided`.

        :seealso: :meth:`isselfcollided` :meth:`closest_point`
        """

        if isinstance(shape, Robot):
            if shape is not self:
                raise TypeError("shape must be an external Shape or this robot itself")
            return self.isselfcollided(q, skip=skip)

        if not skip:
            # The compiled scene update requires a floating-point joint vector.
            if q is not None:
                q = getvector(q, self.n)
            self._update_link_tf(q)
            self.update()
            shape.update()

        for link in self.links:
            if link.iscollided(shape, skip=True):
                return True

        if isinstance(self, rtb.Robot):
            for gripper in self.grippers:
                for link in gripper.links:
                    if link.iscollided(shape, skip=True):
                        return True

        return False

    def collided(
        self, q: ArrayLike | None, shape: Shape | Robot, skip: bool = False
    ) -> bool:
        """
        Check if the robot is in collision with a shape (deprecated)

        :param q: joint configuration, or None for the current configuration
        :param shape: the external shape to check, or this robot itself for
            self-collision checking
        :param skip: Skip setting all shape transforms based on q, use this
            option if using this method in conjunction with Swift to save time
        :returns: True if shapes have collided

        ``robot.collided(q, shape)`` issues a warning and returns the result
        of :meth:`iscollided`.

        :seealso: :meth:`iscollided` :meth:`isselfcollided`
        """

        warn("method collided is deprecated, use iscollided instead", FutureWarning)
        return self.iscollided(q, shape, skip=skip)

    # -------------------------------------------------------------------------- #
    # Motion constraints for QP control
    # -------------------------------------------------------------------------- #

    def joint_velocity_damper(
        self,
        q: NDArray | None = None,
        ps: float = 0.05,
        pi: float = 0.1,
        n: int | None = None,
        gain: float = 1.0,
    ) -> tuple[NDArray, NDArray]:
        """
        Compute the joint velocity damper for QP motion control

        :param q: joint coordinates in joint-index order, defaults to the
            robot's current configuration
        :param ps: The minimum angle (in radians) in which the joint is
            allowed to approach to its limit
        :param pi: The influence angle (in radians) in which the velocity
            damper becomes active
        :param n: The number of leading joint coordinates to consider.
            Defaults to all joints
        :param gain: The gain for the velocity damper
        :returns: tuple of (Ain, Bin) inequality constraint matrices for an optimiser

        Formulates an inequality constraint which, when optimised for will
        make it impossible for the robot to run into joint limits. Requires
        the joint limits of the robot to be specified. See examples/mmc.py
        for use case.

        .. versionchanged:: 1.6.0
            ``q`` and the rows and columns of the result are in joint-index order, and the
            joint limits are now taken in the same order.  For a robot whose joint indices
            are not in link order, the damper used another joint's limits and could leave
            out the constraint for a joint that was close to its own limit.
        """

        if n is None:
            n = self.n

        if q is None:
            q = self.q

        Ain = np.zeros((n, n))
        Bin = np.zeros(n)

        if n == 0:
            return Ain, Bin

        # qlim follows link order, whereas q and the constraint columns follow
        # joint indices. These orders can differ in an explicitly indexed robot.
        jindices = [link.jindex for link in self.links if link.isjoint]
        qlim = self.qlim[:, np.argsort(jindices)]

        for i in range(n):
            if q[i] - qlim[0, i] <= pi:
                Bin[i] = -gain * (((qlim[0, i] - q[i]) + ps) / (pi - ps))
                Ain[i, i] = -1
            if qlim[1, i] - q[i] <= pi:
                Bin[i] = gain * ((qlim[1, i] - q[i]) - ps) / (pi - ps)
                Ain[i, i] = 1

        return Ain, Bin

    def link_collision_damper(
        self,
        shape: CollisionShape,
        q: ArrayLike,
        di: float = 0.3,
        ds: float = 0.05,
        xi: float = 1.0,
        end: Link | None = None,
        start: Link | None = None,
        collision_list: list[Shape] | None = None,
    ) -> Any:
        """
        Compute a collision constrain for QP motion control

        :param ds: The minimum distance in which a joint is allowed to
            approach the collision object shape
        :param di: The influence distance in which the velocity
            damper becomes active
        :param xi: The gain for the velocity damper
        :param end: The end link of the robot to consider
        :param start: The start link of the robot to consider
        :param collision_list: A list of shapes to consider for collision
        :returns: tuple of (Ain, Bin) inequality constraint matrices for an optimiser

        Formulates an inequality constraint which, when optimised for will
        make it impossible for the robot to run into a collision. Requires
        See examples/neo.py for use case.

        The contact-point Jacobian and the obstacle's translational velocity
        are projected onto the separation normal in world coordinates.

        .. versionchanged:: 1.6.0
            The contact-point Jacobian is now evaluated at the closest point and in world
            axes, including the lever arm from the link origin.  It used to be the Jacobian
            of the link origin in the link frame, so a constraint matched the true rate of
            change of the distance only for the first links of a chain, and the error grew
            with the number of joints before the link.  Constrained motion that uses this
            damper changes accordingly.
        """

        end, start, _ = self._get_limit_links(start=start, end=end)

        links, _, _ = self.get_path(start=start, end=end)

        q = np.array(q)
        j = 0
        Ain = None
        bin = None

        def get_link_joint_index(link: Link | None) -> int:
            curr = link
            while curr is not None:
                if curr.isjoint and curr.jindex is not None:
                    return curr.jindex
                curr = curr.parent
            return 0

        def indiv_calculation(link: Link, link_col: CollisionShape, q: NDArray) -> Any:
            d, wTlp, wTcp = link_col.closest_point(shape, di)

            if d is not None and wTlp is not None and wTcp is not None:
                lpTcp = -wTlp + wTcp

                norm = lpTcp / d
                norm_h = np.expand_dims(
                    np.concatenate((norm, [0.0, 0.0, 0.0])),
                    axis=0,
                )

                # Transform the link-origin body Jacobian to the closest
                # point in world axes, including the contact's lever arm.
                # Ignore the robot's end-effector tool for this link pose.
                wTl = self.fkine(q, end=link, tool=SE3())
                cTl = SE3(wTlp).inv() * wTl
                Jlink = self.jacobe(q, start=start, end=link, tool=SE3())
                Jc = cTl.Ad() @ Jlink
                n_dim = Jc.shape[1]
                dp = norm_h @ shape.v
                l_Ain = np.zeros((1, self.n))

                start_jidx = get_link_joint_index(start)
                l_Ain[0, start_jidx : start_jidx + n_dim] = norm_h @ Jc
                l_bin = (xi * (d - ds) / (di - ds)) + dp
            else:  # pragma nocover
                l_Ain = None
                l_bin = None

            return l_Ain, l_bin

        for link in links:
            if link.isjoint:
                j += 1

            if collision_list is None:
                col_list = link.collision
            else:
                col_list = [collision_list[j - 1]]  # pragma nocover

            for link_col in col_list:
                l_Ain, l_bin = indiv_calculation(link, link_col, q)

                if l_Ain is not None and l_bin is not None:
                    if Ain is None:
                        Ain = l_Ain
                    else:
                        Ain = np.concatenate((Ain, l_Ain))

                    if bin is None:
                        bin = np.array(l_bin)
                    else:
                        bin = np.concatenate((bin, l_bin))

        return Ain, bin

    def vision_collision_damper(
        self,
        shape: CollisionShape,
        camera: Robot | SE3 | None = None,
        camera_n: int = 0,
        q: ArrayLike | None = None,
        di: float = 0.3,
        ds: float = 0.05,
        xi: float = 1.0,
        end: str | Link | Gripper | None = None,
        start: str | Link | Gripper | None = None,
        collision_list: Any = None,
    ) -> tuple[NDArray | None, NDArray | None]:  # pragma nocover
        """
        Compute a vision collision constrain for QP motion control

        :param camera: The camera link, either as a robotic link or SE3 pose
        :param camera_n: Degrees of freedom of the camera link
        :param ds: The minimum distance in which a joint is allowed to
            approach the collision object shape
        :param di: The influence distance in which the velocity
            damper becomes active
        :param xi: The gain for the velocity damper
        :param end: The end link of the robot to consider
        :param start: The start link of the robot to consider
        :param collision_list: A list of shapes to consider for collision
        :returns: tuple of (Ain, Bin) inequality constraint matrices for an optimiser

        Formulates an inequality constraint which, when optimised for will
        make it impossible for the robot to run into a line of sight.
        See examples/fetch_vision.py for use case.

        """

        end, start, _ = self._get_limit_links(start=start, end=end)

        links, n, _ = self.get_path(start=start, end=end)

        q = np.array(q)
        j = 0
        Ain = None
        bin = None

        if isinstance(camera, rtb.BaseRobot):
            wTcp = cast(NDArray, camera.fkine(camera.q).A)[:3, 3]
        elif isinstance(camera, SE3):
            wTcp = camera.t
        else:
            raise TypeError("Camera must be a robotic link or SE3 pose")

        wTtp = shape.T[:3, -1]

        # Create line of sight object
        los_mid = SE3((wTcp + wTtp) / 2)
        los_orientation = _rotation_between_vectors(
            np.array([0.0, 0.0, 1.0]),
            wTcp - wTtp,
        )

        los = Cylinder(
            radius=0.001,
            length=np.linalg.norm(wTcp - wTtp),
            base=(los_mid * los_orientation),
        )

        def indiv_calculation(link: Link, link_col: CollisionShape, q: NDArray) -> Any:
            d, wTlp, wTvp = link_col.closest_point(los, di)

            if d is not None and wTlp is not None and wTvp is not None:
                lpTvp = -wTlp + wTvp

                norm = lpTvp / d
                norm_h = np.expand_dims(np.concatenate((norm, [0.0, 0.0, 0.0])), axis=0)

                tool = SE3(
                    (np.linalg.inv(self.fkine(q, end=link).A) @ SE3(wTlp).A)[:3, 3]
                )

                Je = self.jacob0(q, end=link, tool=cast(NDArray, tool.A))
                Je[:3, :] = self._T[:3, :3] @ Je[:3, :]
                n_dim = Je.shape[1]

                if isinstance(camera, Robot):
                    Jv = camera.jacob0(camera.q)
                    Jv[:3, :] = self._T[:3, :3] @ Jv[:3, :]

                    Jv *= np.linalg.norm(wTvp - shape.T[:3, -1]) / los.length

                    dpc = norm_h @ Jv
                    dpc = np.concatenate(
                        (
                            dpc[0, :-camera_n],
                            np.zeros(self.n - (camera.n - camera_n)),
                            dpc[0, -camera_n:],
                        )
                    )
                else:
                    dpc = np.zeros((1, self.n + camera_n))

                dpt = norm_h @ shape.v
                dpt *= np.linalg.norm(wTvp - wTcp) / los.length

                l_Ain = np.zeros((1, self.n + camera_n))
                l_Ain[0, :n_dim] = norm_h @ Je
                l_Ain -= dpc
                l_bin = (xi * (d - ds) / (di - ds)) + dpt
            else:
                l_Ain = None
                l_bin = None

            return l_Ain, l_bin

        for link in links:
            if link.isjoint:
                j += 1

            if collision_list is None:
                col_list = link.collision
            else:
                col_list = collision_list[j - 1]

            for link_col in col_list:
                l_Ain, l_bin = indiv_calculation(link, link_col, q)

                if l_Ain is not None and l_bin is not None:
                    if Ain is None:
                        Ain = l_Ain
                    else:
                        Ain = np.concatenate((Ain, l_Ain))

                    if bin is None:
                        bin = np.array(l_bin)
                    else:
                        bin = np.concatenate((bin, l_bin))

        return Ain, bin

    # -------------------------------------------------------------------------- #
    # Dynamics
    # -------------------------------------------------------------------------- #

    def rne(
        self,
        q: NDArray,
        qd: NDArray,
        qdd: NDArray,
        symbolic: bool = False,
        gravity: ArrayLike | None = None,
    ) -> Any:
        """
        Compute inverse dynamics via recursive Newton-Euler formulation

        :param q: Joint coordinates
        :param qd: Joint velocity
        :param qdd: Joint acceleration
        :param symbolic: If True, supports symbolic expressions
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); defaults to attribute of self
        :returns: Joint force/torques

        ``rne_dh(q, qd, qdd)`` where the arguments have shape (n,) where n is
        the number of robot joints.  The result has shape (n,).

        ``rne_dh(q, qd, qdd)`` where the arguments have shape (m,n) where n
        is the number of robot joints and where m is the number of steps in
        the joint trajectory.  The result has shape (m,n).

        ``rne_dh(p)`` where the input is a 1D array ``p`` = [q, qd, qdd] with
        shape (3n,), and the result has shape (n,).

        ``rne_dh(p)`` where the input is a 2D array ``p`` = [q, qd, qdd] with
        shape (m,3n) and the result has shape (m,n).

        .. rubric:: Notes

        - This version supports symbolic model parameters
        - Verified against MATLAB code

        .. warning::

            Assumes each link's joint is the *last* element of its own ETS
            segment (Featherstone's spatial-vector convention -- fixed
            geometry gets you *to* the joint, the joint is the last thing
            applied before the next link's frame). This is guaranteed for
            any ``Robot``/``ERobot`` built normally, either from a raw ETS
            (``Robot.__init__`` splits it via ``ETS.split()``, whose
            default "last" method enforces this per segment), from a URDF
            (each link's ETS is built fixed-transform-then-joint, in that
            order), or from a ``PoERobot`` (``_update_ets()`` appends the
            joint ET last too). It does **not** hold for a ``DHRobot``
            using standard DH conventions (``mdh=False``), where the joint
            comes *first*, followed by ``d``/``a``/``alpha`` -- calling
            ``Robot.rne(dh_instance, ...)`` directly (bypassing
            ``DHRobot``'s own correct ``rne()``/``rne_python()``) gives
            silently wrong answers. A ``DHRobot`` built with ``mdh=True``
            *is* joint-last (``DHLink._to_ets()``'s MDH branch reorders a
            revolute link's ``d`` translation to precede the joint
            rotation -- valid since a z-rotation and a z-translation
            commute -- so the joint ET is always last regardless of ``d``)
            and works correctly through this path. See rne.md. Revisit this
            guard if the Robot/Link class hierarchy is ever redesigned --
            see https://github.com/petercorke/robotics-toolbox-python/issues/571.
        """
        self._require_dynamics()

        # Checked via the `mdh` attribute rather than isinstance/class name:
        # joint-last compliance tracks the DH convention actually in use
        # (DHLink._to_ets() puts the joint last for mdh=True, not for
        # mdh=False), not the DHRobot class itself -- a DHRobot(mdh=True)
        # instance is structurally fine here (verified numerically against
        # rne_python() with nonzero d/alpha/mass/inertia). Non-DHRobot
        # types have no `mdh` attribute and default (via getattr) to True,
        # since their construction (ETS.split(), URDF, PoERobot's
        # _update_ets()) already guarantees joint-last independently of DH
        # conventions.
        if not getattr(self, "mdh", True):
            raise ValueError(
                "Robot.rne() assumes each link's joint is the last element of "
                "its own ETS segment, which does not hold for a DHRobot built "
                "with mdh=False (standard DH). Call DHRobot's own "
                "rne()/rne_python() instead of Robot.rne(dh_instance, ...) "
                "directly."
            )

        n = self.n
        # n = len(self.links)

        # allocate intermediate variables
        Xup = SE3.Alloc(n)

        v = SpatialVelocity.Alloc(n)
        a = SpatialAcceleration.Alloc(n)
        f = SpatialForce.Alloc(n)
        I = SpatialInertia.Alloc(n)
        s = []  # joint motion subspace

        # Handle trajectory case
        q = getmatrix(q, (None, None))
        qd = getmatrix(qd, (None, None))
        qdd = getmatrix(qdd, (None, None))
        l, _ = q.shape

        if symbolic:  # pragma: nocover
            Q = np.empty((l, n), dtype="O")  # joint torque/force
        else:
            Q = np.empty((l, n))  # joint torque/force

        link_groups: list[list[int]] = []

        # Group each joint together with every static (fixed) link rigidly
        # attached to -- and moving with -- its own output frame: found by
        # walking each static link's ancestry (via .parent, not flat
        # self.links order, so this is correct under branching too) up to
        # its nearest joint. A static link ends up in that joint's group
        # regardless of where it sits relative to the *next* joint in the
        # chain -- immediately after this joint, sandwiched anywhere before
        # the next one, or trailing after the very last joint with nothing
        # further downstream (e.g. a tool flange/mount link, such as URDF
        # Panda's panda_link8). A static link with no joint ancestor at all
        # (rigidly mounted on the immovable base) contributes no joint
        # torque and is dropped.
        #
        # An earlier version grouped a static link with the first joint
        # encountered scanning *forward* -- correct for a trailing run
        # (#636), but wrong for a sandwiched static link (joint_A -> static
        # -> joint_B): that attaches the static link's mass to joint_B's
        # group, when it's actually rigidly welded to joint_A's output and
        # physically independent of joint_B's angle, silently misattributing
        # its torque contribution to the wrong joint (#483).
        group_of_link_idx: dict[int, int] = {}

        # Pose of each static link in the frame of the joint that carries it, or in
        # the root frame if there is none. It follows .parent, since several static
        # links can be mounted on the same link. A link that is not in the dict
        # coincides with that frame.
        static_pose: dict[int, SE3] = {}
        for i, link in enumerate(self.links):
            if link.isjoint:
                link_groups.append([i])
                group_of_link_idx[i] = len(link_groups) - 1
                continue

            parent_idx = None if link.parent is None else self.links.index(link.parent)
            T_parent = None if parent_idx is None else static_pose.get(parent_idx)
            if len(link.ets) > 0:
                T_link = SE3(link.A())
                static_pose[i] = T_link if T_parent is None else T_parent * T_link
            elif T_parent is not None:
                static_pose[i] = T_parent

            if parent_idx is not None:
                group_idx = group_of_link_idx.get(parent_idx)
                if group_idx is not None:
                    link_groups[group_idx].append(i)
                    group_of_link_idx[i] = group_idx

        # Make some intermediate variables
        for i, group in enumerate(link_groups):
            I_int = SpatialInertia()

            # group[0] is always the joint itself (see the grouping loop
            # above); everything after it in the group is a static link
            # rigidly carried by that joint's own output frame, but
            # link.r/link.I are each expressed in that *link's own* frame,
            # not the joint's. Compose their fixed transforms relative to
            # the joint and carry the CoM/inertia into the joint's frame
            # before summing -- otherwise a static link's mass lands in
            # I_int with the wrong moment arm relative to this joint
            # (effectively r=0), which for a non-negligible offset silently
            # drops its contribution to this joint's torque (#636, #483).
            for idx in group:
                link = self.links[idx]

                T_from_joint = static_pose.get(idx)
                if T_from_joint is not None:
                    r = T_from_joint.R @ np.asarray(link.r) + T_from_joint.t
                    Ir = T_from_joint.R @ link.I @ T_from_joint.R.T
                    I_int = I_int + SpatialInertia(m=link.m, r=r, I=Ir)
                else:
                    I_int = I_int + SpatialInertia(m=link.m, r=link.r, I=link.I)

                if link.v is not None:
                    # a flipped joint moves in the negative direction of
                    # its axis, as in fkine and the Jacobians (#1011)
                    sj = link.v.s  # type: ignore[attr-defined]  # ET, not ET2
                    s.append(-sj if link.v.isflip else sj)

            I[i] = I_int

        if gravity is None:
            gravity = self.gravity
        # no dtype= here: gravity may contain SymPy symbols (test_symdyn),
        # and forcing float would break that -- let numpy infer object dtype
        gravity = np.asarray(gravity)
        # gravity is defined in the world frame; rotate into the root link
        # frame via the base orientation before negating to the effective
        # upward acceleration RNE expects -- see rne_python()'s equivalent
        # handling, and rne.md for the bug this fixes (previously ignored
        # self.base entirely). Skipped for an identity base rather than
        # multiplying by R.T unconditionally: with symbolic gravity
        # components, an identity-matrix matmul still introduces spurious
        # "1.0*" float literals into the resulting expression.
        if not np.array_equal(self.base.R, np.eye(3)):
            gravity = self.base.R.T @ gravity
        a_grav = -SpatialAcceleration(gravity)

        # For the following, v, a, f, I, s, Xup are all lists of length n
        # where the indices correspond to the index of the group within
        # link_groups
        # As always, q, qd, qdd are lists of length n, where indices correspond
        # to the jindex of the joint, which is always the first link in the
        # group within link_groups

        for k in range(l):
            qk = q[k, :]
            qdk = qd[k, :]
            qddk = qdd[k, :]

            # forward recursion
            for j, group in enumerate(link_groups):
                # group[0] is always the joint (see the grouping loop
                # above); any static links after it in the group are
                # rigidly carried by this joint's own output frame and are
                # folded into I[j] directly instead, not into this
                # kinematic frame -- v[j]/a[j] stay defined at the joint's
                # own output, matching s[j]/vJ, which are themselves only
                # ever expressed there.
                joint = self.links[group[0]]
                jindex = joint.jindex

                vJ = SpatialVelocity(s[j] * qdk[jindex])

                # transform from parent(j) to j: joint.A() already
                # incorporates any fixed transform within the joint link's
                # own ETS (the joint variable is guaranteed to be the last
                # element of its segment -- see this method's docstring).
                Xup_int = SE3(joint.A(qk[jindex]))  # type: ignore[arg-type]
                if joint.parent is not None:
                    # static links sandwiched between the two joints
                    T_parent = static_pose.get(self.links.index(joint.parent))
                    if T_parent is not None:
                        Xup_int = T_parent * Xup_int
                Xup[j] = Xup_int.inv()

                # group_of_link_idx also covers a joint whose immediate
                # .parent is a static link, or a run of them, rather than
                # another joint directly -- returning None (rather than
                # raising) when that walk reaches the root with no joint
                # ancestor at all (e.g. a static base link, such as URDF
                # Panda's panda_link0), which is kinematically equivalent
                # to .parent being None.
                group_idx = (
                    group_of_link_idx.get(self.links.index(joint.parent))
                    if joint.parent is not None
                    else None
                )

                if group_idx is None:
                    v[j] = vJ
                    a[j] = Xup[j] * a_grav + SpatialAcceleration(s[j] * qddk[jindex])
                else:
                    v[j] = Xup[j] * v[group_idx] + vJ
                    a[j] = (
                        Xup[j] * a[group_idx]
                        + SpatialAcceleration(s[j] * qddk[jindex])
                        + v[j] @ vJ
                    )

                f[j] = I[j] * a[j] + v[j] @ (I[j] * v[j])

            # Backward recursion
            for j in reversed(range(n)):
                group = link_groups[j]
                joint = self.links[group[0]]  # always the joint -- see above

                # next line could be dot(), but fails for symbolic arguments
                Q[k, j] = sum(f[j].A * s[j])

                # add armature inertia and friction -- consistent with
                # DHRobot.rne_python()/ne.c, which both add G^2*Jm*qdd
                # (armature) and subtract link.friction() (viscous B +
                # Coulomb Tc).
                jindex = joint.jindex
                Q[k, j] += (
                    joint.G**2 * joint.Jm * qddk[jindex]
                    - joint.friction(
                        qdk[jindex], coulomb=not symbolic  # type: ignore[arg-type]
                    )
                )

                # See the forward recursion above: group_of_link_idx
                # resolves through any static link(s) between this joint
                # and its nearest joint ancestor, returning None if there
                # isn't one (root).
                group_idx = (
                    group_of_link_idx.get(self.links.index(joint.parent))
                    if joint.parent is not None
                    else None
                )

                if group_idx is not None:
                    # Xup[j] is the child<-parent motion transform (v_child =
                    # Xup[j] * v_parent); propagating a force the other way,
                    # child->parent, needs the transform in the other
                    # direction too. spatialmath's SE3 * SpatialForce applies
                    # the coadjoint of its left operand (since
                    # spatialmath-python 1.1.18, rai-opensource/
                    # spatialmath-python#207), so the un-inverted transform
                    # (Xup[j].inv(), i.e. parent<-child) is what's needed here.
                    f[group_idx] = f[group_idx] + Xup[j].inv() * f[j]

        # The current Q has the length equal to the number of links within the robot
        # rather than the number of joints. We need to remove the static links
        # from the Q array
        # joint_idx = [i for i, link in enumerate(self.links) if link.isjoint]

        if l == 1:
            return Q[0]
        else:  # pragma nocover
            return Q


# ============================================================================= #
# ================= URDFRobot Class =========================================== #
# ============================================================================= #


# class URDFRobot(Robot):
#     """A Robot subclass that initialises from a URDF or xacro file.

#     Model classes should subclass this and call ``super().__init__()`` with
#     the path and manufacturer::

#         class vx300(URDFRobot):
#             def __init__(self):
#                 super().__init__(
#                     "trossen_descriptions/urdf/vx300.urdf.xacro",
#                     manufacturer="Trossen Robotics",
#                 )
#     """

#     def __init__(
#         self,
#         urdf_path: "str | Path",
#         manufacturer: str = "",
#         gripper_link_index: "int | None" = None,
#         **kwargs,
#     ):
#         elinks, name = self.URDF_file(urdf_path)
#         if gripper_link_index is not None:
#             kwargs["gripper_links"] = elinks[gripper_link_index]
#         super().__init__(elinks, name=name, manufacturer=manufacturer, **kwargs)


# ============================================================================= #
# ================= Robot2 Class ============================================== #
# ============================================================================= #


class Robot2(BaseRobot[Link2]):
    def __init__(self, arg: Any, **kwargs: Any) -> None:
        if isinstance(arg, ETS2):
            # we're passed an ETS string
            links = []
            # chop it up into segments, a link frame after every joint
            # split()'s default "last" method folds any base content into
            # the first segment, so `base` is always empty and dropped;
            # `gripper` holds trailing constant content, if any, and
            # becomes one extra static (non-joint) link.
            _, *segs, gripper = arg.split()
            if gripper:
                segs.append(gripper)
            parent = None
            for j, ets_j in enumerate(segs):
                elink = Link2(ETS2(ets_j), parent=parent, name=f"link{j:d}")
                parent = elink
                if (
                    elink.qlim is None
                    and elink.v is not None
                    and elink.v.qlim is not None
                ):  # pragma nocover
                    elink.qlim = elink.v.qlim
                links.append(elink)

        elif smb.islistof(arg, Link2):
            links = arg

        else:  # pragma nocover
            raise TypeError("constructor argument must be ETS2 or list of Link2")

        super().__init__(links, **kwargs)

        # Should just set it to None
        self.base = SE2()  # override superclass

    @property
    def base(self) -> SE2:
        """
        Get/set robot base transform

        :returns: robot tool transform

        ``robot.base`` is the robot base transform

        - ``robot.base = ...`` checks and sets the robot base transform

        .. rubric:: Notes

        - The private attribute ``_base`` will be None in the case of
            no base transform, but this property will return ``SE3()`` which
            is an identity matrix.
        """
        if self._base is None:  # type: ignore[has-type]  # pragma nocover
            self._base = SE2()

        # return a copy, otherwise somebody with
        # reference to the base can change it
        return self._base.copy()

    @base.setter
    def base(self, T: Any) -> None:
        if isinstance(T, SE2):
            self._base = T
        elif SE2.isvalid(T):  # pragma nocover
            self._tool = SE2(T, check=True)

    def jacob0(self, q: Any, start: Any = None, end: Any = None) -> Any:
        return self.ets(start, end).jacob0(q)

    def jacobe(self, q: Any, start: Any = None, end: Any = None) -> Any:
        return self.ets(start, end).jacobe(q)

    def fkine(self, q: Any, end: Any = None, start: Any = None) -> Any:
        return self.ets(start, end).fkine(q)

    @property
    def reach(self) -> float:
        r"""
        Reach of the robot

        :returns: Maximum reach of the robot
        :rtype: float

        A conservative estimate of the reach of the robot. It is computed as
        the sum of the translation lengths along the longest branch, including
        compound transforms. Base and tool transforms are not included.

        Computed on the first access. If kinematic parameters
        subsequently change this will not be reflected.

        .. rubric:: Notes

        - Probably an overestimate of reach
        - For a prismatic joint, bounds the displacement over ``qlim``,
          including its offset and flip. Without limits, only the fixed
          offset contributes; unbounded joint travel cannot be estimated.

        """

        # TODO
        # This should be a start, end method and compute the reach based on the
        # given ets. Then use an lru_cache to speed up return

        if self._reach is None:
            d_all: list[float] = []
            for link in self.ee_links:
                d: float = 0
                while True:
                    for et in link.ets:
                        if et.istranslation:
                            if et.isjoint:
                                # the length of a prismatic joint depends on the
                                # joint limits.  They might be set in the ET
                                # or in the Link depending on how the robot
                                # was constructed
                                qlim = link.qlim if link.qlim is not None else et.qlim
                                if qlim is not None:
                                    travel = -qlim if et.isflip else qlim
                                    d += max(abs(travel + et.offset))
                                else:
                                    d += abs(cast(float, et.offset))
                            else:
                                d += abs(cast(float, et.param))
                        elif not et.iselementary:
                            d += float(np.linalg.norm(et.A()[:-1, -1]))
                    link = link.parent  # type: ignore[assignment]
                    if link is None or isinstance(link, str):
                        d_all.append(d)
                        break

            self._reach = max(d_all)
        return self._reach

    def fkine_all(self, q: ArrayLike) -> SE2:
        """
        Compute the pose of every link frame

        :param q: The joint configuration
        :returns: Pose of all links

        ``T = robot.fkine_all(q)`` is  an SE3 instance with ``robot.nlinks +
        1`` values:

        - ``T[0]`` is the base transform
        - ``T[i]`` is the pose of link whose ``number`` is ``i``

        .. rubric:: References

        - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
          Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).

        """

        q = getvector(q)

        Tbase = SE2(self.base)  # add base, also sets the type

        linkframes = Tbase.__class__.Alloc(self.nlinks + 1)
        linkframes[0] = Tbase

        def recurse(Tall: Any, Tparent: Any, q: Any, link: Any) -> None:
            # if joint??
            T = Tparent
            while True:
                T *= SE2(link.A(q[link.jindex]))

                Tall[link.number] = T

                if link.nchildren == 0:
                    # no children
                    return
                elif link.nchildren == 1:
                    # one child -- see the SE3 fkine_all's identical comment
                    # above (Robot.fkine_all): don't stop at ee_links, a
                    # nominal end-effector can still have real children
                    # (e.g. a mounted gripper) that fkine_all() must also
                    # compute.
                    link = link.children[0]
                    continue
                else:
                    # multiple children
                    for child in link.children:
                        recurse(Tall, T, q, child)
                    return

        recurse(linkframes, Tbase, q, self.links[0])

        return linkframes
