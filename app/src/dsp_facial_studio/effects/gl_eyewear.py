"""Qt OpenGL eyewear. A surface belongs to the GUI and each context to its render worker."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import (
    QGuiApplication,
    QImage,
    QMatrix4x4,
    QOffscreenSurface,
    QOpenGLContext,
    QSurfaceFormat,
    QVector3D,
    QVector4D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)

from dsp_facial_studio.vision.head_pose import NASAL_IDS, POSE_POINTS, reference_point

from .acetate import FrameDimensions, acetate_mesh
from .catalog import get_glasses_preset
from .color import linear_to_srgb, srgb_to_linear
from .eyewear_mesh import NOSE_CONTACTS
from .glasses import GlassesFit, GlassesResult
from .pose_glasses import _CHEEKS, _FACE, _bridge_shadow, _pupils_visible, _temple_matte
from .temple_fit import (
    EarFit,
    arm_contacts,
    ear_surface,
    fit_hooks,
    fit_offsets,
    rear_depth,
    split_contacts,
)

_VERTEX = """
#version 330 core
layout(location=0) in vec3 at;
layout(location=1) in vec3 normal;
layout(location=2) in float material;
uniform mat4 pose;
uniform float archShift, nasalShift, noseWidth;
uniform vec4 leftContact, rightContact;
uniform vec3 nasalBase, nasalAcross, nasalDown;
uniform float nasalRelief[NASAL_COUNT];
uniform vec4 crop, intrinsics, fit;
uniform vec3 screenX, screenY, leftSeat, rightSeat;
out vec3 n, view;
out float rear, style, hook;
void main() {
    vec3 p=at;
    if (material >= 0.) {
        p *= intrinsics.w;
        float hinge = smoothstep(-1., 5.46, at.z);
        float nose = smoothstep(0.,.55,abs(at.x))*(1.-smoothstep(.9,2.55,abs(at.x)));
        p.x = p.x * fit.x + sign(p.x) * (fit.y * hinge + nasalShift * nose);
        p.yz += fit.zw * (1. - hinge);
        vec3 adjustment=at.x<0. ? leftSeat : rightSeat;
        // Preserve calibrated hook dimensions relative to the ear even
        // when the front scale or head-width estimate changes.
        vec4 contact=at.x<0. ? leftContact : rightContact;
        if (contact.w>0.)
            adjustment += (at-contact.xyz)*(vec3(1.)-intrinsics.w*vec3(fit.x,1.,1.));
        p += adjustment * smoothstep(0., 7., at.z);
    } else if (material == -1.) {
        // Scale the lateral surface about the midline, keeping its
        // posterior seam closed. The ear shields are already head-local.
        p.x += sign(p.x)*archShift*smoothstep(1.856432,7.743095,abs(p.x));
        float sidewall=smoothstep(0.,.563221,abs(p.x))*(1.-smoothstep(.563221,1.856432,abs(p.x)));
        p.x += sign(p.x)*noseWidth*sidewall*(1.-smoothstep(-2.1,0.,p.z));
        // Taper out before the canthi, forehead and mouth. Fit in head
        // coordinates so the nose and the glasses use the same projection.
        float support=(1.-smoothstep(.91,1.856432,abs(at.x)))
                      *smoothstep(-2.,-.65,at.y)*(1.-smoothstep(2.34,4.34,at.y));
        p += support*(nasalBase+at.x*nasalAcross+at.y*nasalDown);
        // Depth-only vertices carry their relief slot in the unused normal.
        // Perspective interpolation across shared edges preserves coverage.
        if (normal.x >= 0.) p.z += nasalRelief[int(normal.x)];
    } else if (material < -2.) {
        // Unmarked ear. Match the stock arm's underside at z=7 exactly.
        bool left=material == -3.;
        vec3 rest=(left ? leftContact.xyz : rightContact.xyz)*intrinsics.w;
        rest.x=rest.x*fit.x+sign(rest.x)*fit.y;
        p += rest + (left ? leftSeat : rightSeat);
    }
    vec3 camera = (pose * vec4(p,1.)).xyz;
    vec2 pixels = camera.xy / camera.z * intrinsics.x + intrinsics.yz;
    pixels = vec2(dot(screenX,vec3(pixels,1.)), dot(screenY,vec3(pixels,1.)));
    // PnP projects pixel centers at integers, GL viewports start at a pixel edge.
    vec2 ndc = 2. * (pixels + vec2(.5) - crop.xy) / crop.zw - 1.;
    // Forward +Z in cm. Near=1, far=2001. Window depth is 1.0005*(1-1/Z).
    gl_Position = vec4(ndc.x * camera.z, -ndc.y * camera.z, 1.001 * camera.z - 2.001, camera.z);
    // Slight curvature spreads reflected light over the flat acetate front.
    vec3 surfaceNormal=normal;
    if (material == 0. && normal.z < -.95 && at.z < -2.5)
        surfaceNormal.xy += vec2(.023*at.x, .072*(at.y-.20));
    n = normalize(mat3(pose) * surfaceNormal);
    view = -camera;
    // Fade only behind the hinge. The dark-pixel proxy alone cannot
    // establish foreground hair over the entire near-side arm.
    rear = smoothstep(.2, 5.46, p.z);
    hook = smoothstep(7.,9.,at.z);
    style = material;
}
"""
_VERTEX = _VERTEX.replace("NASAL_COUNT", str(len(NASAL_IDS)))
_FLAT_RELIEF = (0.0,) * len(NASAL_IDS)
_FRAGMENT = """
#version 330 core
uniform sampler2D hair;
uniform vec4 crop;
in vec3 n, view;
in float rear, style, hook;
out vec4 pixel;
void main() {
    if (style < 0.) { pixel=vec4(0.); return; }
    vec3 look=normalize(view);
    vec3 N=normalize(n);
    if (dot(N,look) < 0.) discard;
    vec3 key=normalize(vec3(-.46,-.62,-.65));
    vec3 fill=normalize(vec3(.55,-.33,-.76));
    float soft=pow(max(dot(N,normalize(key+look)),0.), 20.);
    float stripe=pow(max(dot(N,normalize(fill+look)),0.), 53.);
    float lambert=.28+.52*max(dot(N,key),0.)+.18*max(dot(N,fill),0.);
    vec3 c;
    float alpha=1.;
    if (style > 2.5) {
        c=vec3(.41,.37,.32)*lambert+.13*soft;
        alpha=.55;
    } else if (style > 1.5) {
        float fresnel=pow(1.-clamp(dot(N, look),0.,1.), 4.);
        alpha=.038+.085*soft+.065*stripe+.07*fresnel;
        c=mix(vec3(.47,.57,.62),vec3(.86,.92,.96), max(soft,stripe));
    } else if (style > .5) {
        c=vec3(.31,.215,.105)*lambert+vec3(.53,.43,.28)*(.55*soft+.4*stripe);
    } else {
        // Polished black acetate, broad studio reflection and grazing sheen.
        vec3 reflected=reflect(-look,N);
        float fresnel=.042+.958*pow(1.-clamp(dot(N,look),0.,1.),5.);
        float roughness=.28;
        float edge=roughness*roughness;
        float window=1.-smoothstep(.08,.08+edge,abs(reflected.y+.38));
        window*=1.-smoothstep(.58,.82,abs(reflected.x+.20));
        vec3 environment=vec3(.12,.14,.16)*(.55-.45*reflected.y)
                         +vec3(.86,.91,1.)*window;
        c=vec3(.008,.008,.009)*lambert+fresnel*environment
          +vec3(.94,.91,.86)*(.035*soft+.105*stripe);
    }
    vec2 uv=vec2(gl_FragCoord.x / (2.*crop.z), 1.-gl_FragCoord.y / (2.*crop.w));
    vec3 occluder=texture(hair, uv).rgb;
    float visibilityCue=mix(1.,mix(.65,1.,hook),occluder.b);
    alpha *= 1. - .96 * max(rear * visibilityCue * occluder.r, smoothstep(.72,.94,occluder.g));
    if (alpha < .005) discard;
    pixel=vec4(clamp(c,0.,1.)*alpha,alpha);
}
"""
_TRANSFORM = np.array(((1.0, 0, 0), (0, 1.0, 0)))


_DEFAULT_DIMENSIONS = FrameDimensions()


class EyewearPlacementError(ValueError):
    """A particular projected frame is unsuitable; the GL lane stays usable."""


def make_surface() -> QOffscreenSurface | None:
    """Create on the GUI thread after QApplication, return None if unavailable."""
    if not QGuiApplication.instance():
        return None
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    # Match the application screen's reality on Windows rather than a widget FBO.
    fmt.setDepthBufferSize(24)
    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()
    if surface.isValid():
        return surface
    surface.destroy()
    return None


@lru_cache(3)
def load_assets(dimensions=_DEFAULT_DIMENSIONS):
    path = Path(__file__).with_name("assets") / "eyewear.npz"
    with np.load(path, allow_pickle=False) as data:
        metal = data["metal_vertices"]
        assets = {
            "acetate": acetate_mesh(dimensions),
            "metal": tuple(
                np.ascontiguousarray(metal[data[f"metal_{part}"]]) for part in ("solid", "lens")
            ),
        }
        for parts in assets.values():
            for piece in parts:
                piece.setflags(write=False)
    return assets


@lru_cache(6)
def _inner_arm(style, dimensions=_DEFAULT_DIMENSIONS):
    # Nearest complete cross-section at or behind the canonical temple.
    vertices = load_assets(dimensions)[style][0]
    z = vertices[:, 2]
    first = z[z >= reference_point(356)[2]].min()
    return float(np.abs(vertices[(z >= first) & (z < first + 0.25), 0]).min())


def _arm_fit(style, fit, scale, dimensions=_DEFAULT_DIMENSIONS):
    # Move only the arms. The lens centers and bridge retain their original fit.
    width, arch_shift, y, z = fit
    clearance = reference_point(356)[0] + arch_shift - _inner_arm(style, dimensions) * scale * width
    if style == "acetate":
        clearance += dimensions.temple_spread_mm / 20
    return width, clearance, y, z


def _seat_frame(style, fit, scale, dimensions=_DEFAULT_DIMENSIONS):
    width, clearance, y, z = _arm_fit(style, fit, scale, dimensions)
    if style == "metal":
        # The rear of the gold rim at nose height sits 2.47 units ahead
        # of the eyes. Seat it against the nasal proxy with 0.02 clearance.
        z += float(np.clip(2.47 * scale + NOSE_CONTACTS[0, 2] - 0.02, 0.0, 0.35))
    return width, clearance, y, z


def _fit_vertices(points, tuning, scale):
    # Mirror the vertex shader in camera coordinates (x right, y down, z away).
    z = np.clip((points[:, 2] + 1) / 6.46, 0, 1)
    bend = z**2 * (3 - 2 * z)
    points = points * scale
    points[:, 0] = points[:, 0] * tuning[0] + np.sign(points[:, 0]) * tuning[1] * bend
    points[:, 1:] += (1 - bend[:, None]) * np.asarray(tuning[2:])
    return points


def _seat_offsets(style, pose, scale, dimensions):
    """Move each arm's existing bend to a bounded upper-ear estimate.

    Local cm, viewer left first. Scale the front as requested without
    shrinking the wearer. The bent tips continue inward behind the seat.
    """
    arch = pose.eyewear_fit[1]
    depth = 8.25 + 0.45 * arch
    # Nominal bend stations measured on the two meshes before deformation.
    if style == "acetate":
        # Preserve the independent length adjustment about the stock bend.
        bend = 7.0
        height = -0.76
    else:
        bend, height = 7.2, -1.07
    # The lateral clearance at the arch is already set by _arm_fit.
    return np.array(
        [
            (0.0, -0.72 + h - height * scale, depth + calibration / 10 - bend * scale)
            for h, calibration in zip(
                pose.temple_heights, dimensions.ear_depth_offsets_mm, strict=True
            )
        ]
    )


def _uniforms(program, required, optional=()):
    """Optimized-out optional inputs are absent. Location zero is valid."""
    if not program.isLinked():
        raise RuntimeError("Eyewear shader program is not linked.")
    locations = {}
    for name in (*required, *optional):
        location = program.uniformLocation(name)
        if location >= 0:
            locations[name] = location
        elif name in required:
            raise RuntimeError(f"Required eyewear uniform unavailable: {name}")
    return locations


@lru_cache(1)
def _canonical_mesh():
    path = Path(__file__).with_name("assets") / "face_depth.npz"
    with np.load(path, allow_pickle=False) as asset:
        return asset["points"], asset["triangles"]


@lru_cache(1)
def _head_surface():
    """Dense canonical face with a closed posterior proxy, in head-local cm.

    Sweep the 36 edges of the face oval along quarter ellipses to the
    posterior pole at the previous sagittal limit. This approximates a
    skull, not measured depth. See assets/face_depth.LICENSE.txt.
    """
    face, indices = _canonical_mesh()
    edges = np.stack((indices, np.roll(indices, 1, axis=1)), axis=-1).reshape(-1, 2)
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = face[pairs[counts == 1]]
    strips = [face[indices]]
    last = boundary
    for angle in np.linspace(0, np.pi / 2, 9)[1:-1]:
        ring = boundary * np.float32(np.cos(angle))
        ring[:, :, 2] = boundary[:, :, 2] + (15 - boundary[:, :, 2]) * np.sin(angle)
        strips.extend(
            (np.concatenate((last, ring[:, :1]), 1), np.concatenate((ring, last[:, 1:]), 1))
        )
        last = ring
    pole = np.zeros((len(boundary), 1, 3), np.float32)
    pole[:, :, 2] = 15
    strips.append(np.concatenate((last, pole), 1))
    surface = np.concatenate(strips)
    surface.setflags(write=False)
    return surface


def _depth_vertices(ear_fit):
    # Separate material tags keep personalized ear positions independent
    # of the arch width correction applied to the generic face.
    groups = []
    surfaces = [(-1, _head_surface()), (-2, rear_depth(ear_fit))]
    if ear_fit is None or ear_fit.left is None:
        surfaces.append((-3, ear_surface(-1)))
    if ear_fit is None or ear_fit.right is None:
        surfaces.append((-4, ear_surface(1)))
    for tag, surface in surfaces:
        xyz = surface.reshape(-1, 3)
        auxiliary = np.ones_like(xyz)
        if tag == -1:
            # Use topology rather than rounded positions so all triangles
            # sharing a vertex move together. Exclude the posterior cap.
            points, triangles = _canonical_mesh()
            slots = np.full(len(points), -1, np.float32)
            slots[list(NASAL_IDS)] = np.arange(len(NASAL_IDS))
            auxiliary[:, 0] = -1
            auxiliary[: triangles.size, 0] = slots[triangles.ravel()]
        groups.append(np.column_stack((xyz, auxiliary, np.full(len(xyz), tag, np.float32))))
    return np.concatenate(groups)


class OpenGLEyewear:
    """Own one lazy context and its buffers. Call render and close on the same lane."""

    def __init__(
        self,
        surface: QOffscreenSurface,
        *,
        dimensions=_DEFAULT_DIMENSIONS,
        ear_fit: EarFit | None = None,
    ) -> None:
        self.dimensions = dimensions
        self.ear_fit = ear_fit
        self.contacts = {}
        self.surface = surface
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(surface.format())
        self.ctx.setScreen(surface.screen())
        self.program = self.vao = self.supersampled = self.resolve = None
        self.buffers = {}
        self.renderer = ""
        if not self.ctx.create() or not self.ctx.makeCurrent(surface):
            self.ctx = None
            raise RuntimeError("Qt could not create a current OpenGL 3.3 context.")
        try:
            self.gl = self.ctx.functions()
            self.renderer = str(self.gl.glGetString(0x1F01))
            program = self.program = QOpenGLShaderProgram()
            if not (
                program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX)
                and program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT)
                and program.link()
            ):
                raise RuntimeError(program.log())
            if any(s in self.renderer.lower() for s in ("llvmpipe", "software", "gdi generic")):
                raise RuntimeError(f"OpenGL selected a software renderer ({self.renderer}).")
            self.uniforms = _uniforms(
                program,
                (
                    "pose",
                    "crop",
                    "intrinsics",
                    "fit",
                    "screenX",
                    "screenY",
                    "archShift",
                    "nasalShift",
                    "noseWidth",
                    "nasalBase",
                    "nasalAcross",
                    "nasalDown",
                    "nasalRelief[0]",
                    "leftContact",
                    "rightContact",
                    "leftSeat",
                    "rightSeat",
                    "hair",
                ),
            )
            self.vao = QOpenGLVertexArrayObject()
            if not self.vao.create():
                raise RuntimeError("OpenGL vertex array creation failed.")
            self.buffers["face"] = self._upload(_depth_vertices(ear_fit))
            self.bounds = {}
            self.hook_bounds = {}
            for style, parts in load_assets(dimensions).items():
                self.contacts[style] = arm_contacts(parts[0])
                if ear_fit is not None:
                    solid = split_contacts(fit_hooks(parts[0], ear_fit), ear_fit)
                    parts = solid, parts[1]
                    # Calibrated tails no longer shrink with the front frame.
                    # Include their fixed head-local bounds in the render ROI.
                    tails = []
                    for i, target in enumerate((ear_fit.left, ear_fit.right)):
                        if target is not None:
                            keep = (solid[:, 2] >= 7) & ((solid[:, 0] > 0) == bool(i))
                            tails.append(solid[keep, :3] - self.contacts[style][i] + target)
                    tail = np.concatenate(tails)
                    lo, hi = tail.min(0), tail.max(0)
                    self.hook_bounds[style] = np.array(
                        [
                            (x, y, z)
                            for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])
                        ]
                    )
                data = np.concatenate(parts)
                lo, hi = data[:, :3].min(axis=0), data[:, :3].max(axis=0)
                self.bounds[style] = np.array(
                    [
                        (x, y, z)
                        for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])
                    ]
                )
                for label, vertices in zip(("frame", "lens"), parts, strict=True):
                    self.buffers[f"{style}/{label}"] = self._upload(vertices)
        except Exception:
            self.close()
            raise
        finally:
            if self.ctx is not None:
                self.ctx.doneCurrent()

    @staticmethod
    def _upload(vertices):
        buffer = QOpenGLBuffer()
        if not buffer.create() or not buffer.bind():
            raise RuntimeError("OpenGL vertex buffer allocation failed.")
        buffer.allocate(vertices.tobytes(), vertices.nbytes)
        buffer.release()
        return buffer, len(vertices)

    def _draw(self, key):
        buffer, count = self.buffers[key]
        if not buffer.bind():
            raise RuntimeError("OpenGL vertex buffer binding failed.")
        for location, offset, components in ((0, 0, 3), (1, 12, 3), (2, 24, 1)):
            self.program.enableAttributeArray(location)
            self.program.setAttributeBuffer(location, 0x1406, offset, components, 28)
        self.gl.glDrawArrays(0x0004, 0, count)
        buffer.release()

    def _targets(self, width, height):
        extent = ((width + 31) // 32 * 32, (height + 31) // 32 * 32)
        if self.resolve is not None and (self.resolve.width(), self.resolve.height()) == extent:
            return
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
        self.supersampled = QOpenGLFramebufferObject(2 * extent[0], 2 * extent[1], fmt)
        self.resolve = QOpenGLFramebufferObject(*extent)
        if (
            not self.supersampled.isValid()
            or self.supersampled.attachment() == QOpenGLFramebufferObject.Attachment.NoAttachment
            or not self.resolve.isValid()
        ):
            raise RuntimeError("OpenGL eyewear framebuffer allocation failed.")

    def _seats(self, style, pose, tuning, size):
        offsets = _seat_offsets(style, pose, size, self.dimensions)
        if self.ear_fit is None:
            return offsets
        return fit_offsets(offsets, self.contacts[style], self.ear_fit, tuning, size)

    def _raster(self, style, roi, pose, transform, tuning, size, matte, front):
        ys, xs = roi
        width, height = xs.stop - xs.start, ys.stop - ys.start
        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("OpenGL eyewear context lost.")
        tex = None
        try:
            self._targets(width, height)
            hair = np.zeros((height, width, 4), np.uint8)
            hair[..., 0] = np.rint(np.clip(matte, 0, 1) * 255)
            if front is not None:
                hair[..., 1] = np.rint(np.clip(front, 0, 1) * 255)
            else:
                hair[..., 2] = 255  # inferred, not an explicit occlusion mask
            hair[..., 3] = 255
            tex = QOpenGLTexture(
                QImage(hair.data, width, height, 4 * width, QImage.Format.Format_RGBA8888),
                QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps,
            )
            if not tex.isCreated():
                raise RuntimeError("OpenGL hair matte upload failed.")
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            gl = self.gl
            if not self.supersampled.bind() or not self.program.bind():
                raise RuntimeError("OpenGL eyewear draw target binding failed.")
            if gl.glGetIntegerv(0x8B8D) != self.program.programId():  # GL_CURRENT_PROGRAM
                raise RuntimeError("Unexpected OpenGL program bound for eyewear.")
            self.vao.bind()
            gl.glViewport(0, 0, 2 * width, 2 * height)
            gl.glDisable(0x0C11)
            gl.glDisable(0x0BD0)  # Dithering can perturb small premultiplied alpha values.
            gl.glEnable(0x0B71)
            gl.glDepthFunc(0x0201)
            gl.glDepthMask(True)
            gl.glColorMask(True, True, True, True)
            gl.glClearColor(0, 0, 0, 0)
            gl.glClear(0x4000 | 0x0100)
            p = self.program
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = pose.rotation, pose.translation
            u = self.uniforms
            p.setUniformValue(u["pose"], QMatrix4x4(*matrix.flatten()))
            p.setUniformValue(u["crop"], QVector4D(xs.start, ys.start, width, height))
            p.setUniformValue(
                u["intrinsics"],
                QVector4D(pose.camera[0, 0], *pose.camera[:2, 2], size),
            )
            p.setUniformValue(u["fit"], QVector4D(*tuning))
            # PySide can route a Python float to the unsigned scalar overload.
            gl.glUniform1f(u["archShift"], float(pose.eyewear_fit[1]))
            surface = pose.nasal_surface
            gl.glUniform1f(u["noseWidth"], float(pose.nasal_offset) if surface is None else 0.0)
            for i, key in enumerate(("nasalBase", "nasalAcross", "nasalDown")):
                p.setUniformValue(
                    u[key], QVector3D() if surface is None else QVector3D(*surface[i])
                )
            relief = pose.nasal_relief if surface is not None else None
            if relief is None or len(relief) != len(NASAL_IDS):
                relief = _FLAT_RELIEF
            gl.glUniform1fv(u["nasalRelief[0]"], len(NASAL_IDS), relief)
            targets = (self.ear_fit.left, self.ear_fit.right) if self.ear_fit else (None, None)
            for i, key in enumerate(("leftContact", "rightContact")):
                p.setUniformValue(
                    u[key], QVector4D(*self.contacts[style][i], float(targets[i] is not None))
                )
            gl.glUniform1f(u["nasalShift"], pose.nasal_offset if style == "acetate" else 0.0)
            left, right = self._seats(style, pose, tuning, size)
            p.setUniformValue(u["leftSeat"], QVector3D(*left))
            p.setUniformValue(u["rightSeat"], QVector3D(*right))
            gl.glUniform1i(u["hair"], 0)
            p.setUniformValue(u["screenX"], QVector3D(*transform[0]))
            p.setUniformValue(u["screenY"], QVector3D(*transform[1]))
            tex.bind(0)
            # 1. Depth only. Nearest head surface wins, including both sides
            # of the nose and the fixed personalized ear shields.
            gl.glDisable(0x0BE2)
            gl.glColorMask(False, False, False, False)
            self._draw("face")
            gl.glColorMask(True, True, True, True)
            # 2. Solid depth writers, including coverage at hair boundaries.
            # The shader already emits premultiplied coverage.
            self._draw(f"{style}/frame")
            # 3. Transparent lenses test against both opaque layers without
            # becoming depth occluders. Restore writes for the next clear.
            gl.glEnable(0x0BE2)
            gl.glBlendFunc(1, 0x0303)
            gl.glDepthMask(False)
            try:
                self._draw(f"{style}/lens")
            finally:
                gl.glDepthMask(True)
            self.vao.release()
            p.release()
            gl.glDisable(0x0BE2)
            rect = QRect(0, 0, width, height)
            QOpenGLFramebufferObject.blitFramebuffer(
                self.resolve,
                rect,
                self.supersampled,
                QRect(0, 0, 2 * width, 2 * height),
                0x4000,
                0x2601,
            )
            picture = self.resolve.toImage().copy(0, self.resolve.height() - height, width, height)
            picture = picture.convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
            packed = np.frombuffer(picture.constBits(), np.uint8).reshape(height, width, 4)
            return packed.astype(np.float32) / 255
        finally:
            if tex is not None:
                tex.destroy()
            self.ctx.doneCurrent()

    def render(
        self, image, pose, settings, *, screen_transform=None, hair_alpha=None, pupil_margin=0.0
    ):
        style = "metal" if settings.preset_id == "glasses.gold-frame" else "acetate"
        transform = _TRANSFORM if screen_transform is None else screen_transform
        tuning = _seat_frame(style, pose.eyewear_fit, settings.scale, self.dimensions)
        # Enclose both ends of the smooth bend even for inward adjustments.
        corners = self.bounds[style]
        bounds = corners * settings.scale
        bounds[:, 0] *= tuning[0]
        bounds[:, 0] += np.sign(bounds[:, 0]) * max(0.0, tuning[1])
        offsets = self._seats(style, pose, tuning, settings.scale)
        bounds[:, 1:] += np.sign(bounds[:, 1:]) * np.abs(tuning[2:])
        bounds += np.where(
            bounds > 0,
            np.maximum(offsets.max(0), 0),
            np.minimum(offsets.min(0), 0),
        )
        if self.ear_fit is not None:
            bounds = np.vstack((bounds, self.hook_bounds[style]))
        projected, depth = pose.project(bounds, transform)
        h, w = image.shape[:2]
        x0, y0 = np.maximum(np.floor(projected.min(axis=0)).astype(int) - 3, 0)
        x1, y1 = np.minimum(np.ceil(projected.max(axis=0)).astype(int) + 4, (w, h))
        if x1 <= x0 or y1 <= y0 or depth.min() <= 1 or (x1 - x0) * (y1 - y0) > 450_000:
            raise EyewearPlacementError("Asset eyewear bounds exceed the supported render region.")
        roi = (slice(y0, y1), slice(x0, x1))
        eye, _ = pose.project(POSE_POINTS[:4], transform)
        centers = eye.reshape(2, 2, 2).mean(axis=1)
        delta = centers[1] - centers[0]
        iod = float(np.linalg.norm(delta))
        cheeks, _ = pose.project(_CHEEKS, transform)
        matte = _temple_matte(image, roi, cheeks, iod) if hair_alpha is None else hair_alpha[roi]
        proxy = _fit_vertices(_FACE.reshape(-1, 3), (1.0, pose.eyewear_fit[1], 0.0, 0.0), 1.0)
        face_xy, _ = pose.project(proxy, transform)
        skin = np.zeros(matte.shape, np.uint8)
        hull = cv2.convexHull(np.rint(face_xy - (x0, y0)).astype(np.int32))
        cv2.fillConvexPoly(skin, hull, 1)
        front = matte * skin if hair_alpha is not None else None
        layer = self._raster(style, roi, pose, transform, tuning, settings.scale, matte, front)
        coverage = layer[..., 3]
        if not coverage.any():
            raise EyewearPlacementError("Asset eyewear is not visible.")
        if not _pupils_visible(coverage, roi, eye, margin=pupil_margin, checks=pose.pupil_checks):
            raise EyewearPlacementError("Asset eyewear obstructs the eye region.")
        contacts, _ = pose.project(NOSE_CONTACTS, transform)
        shadow = _bridge_shadow(roi, contacts, iod, skin * (1 - matte), style == "metal")
        total = settings.opacity * (coverage + (1 - coverage) * shadow)
        active = total > 0
        out = image.copy()
        alpha = np.zeros((h, w), np.float32)
        out[roi][active] = linear_to_srgb(
            np.clip(
                srgb_to_linear(image[roi][active]) * (1 - total[active, None])
                + settings.opacity * layer[active, :3],
                0,
                1,
            )
        )
        alpha[roi] = total
        eyes = get_glasses_preset(settings.preset_id).reference_eyes
        fit = GlassesFit(
            tuple(centers.mean(axis=0)),
            iod / (eyes[1][0] - eyes[0][0]),
            iod,
            math.degrees(math.atan2(*delta[::-1])),
            ("detected", "detected"),
        )
        return GlassesResult(out, alpha, fit, renderer="Asset OpenGL glasses")

    def close(self):
        context, self.ctx = self.ctx, None
        if context is None:
            return
        if context.makeCurrent(self.surface):
            try:
                for buffer, _ in self.buffers.values():
                    buffer.destroy()
                if self.vao is not None:
                    self.vao.destroy()
                self.supersampled = self.resolve = self.program = self.vao = None
            finally:
                context.doneCurrent()
        else:
            self.supersampled = self.resolve = None
            self.program = self.vao = None
        self.buffers.clear()


class EyewearRenderer:
    """CPU or lazy OpenGL with a preserved CPU result on backend failure."""

    def __init__(self, surface=None, *, requested="cpu", ear_fit=None):
        self.ear_fit = ear_fit
        self.surface = surface
        self.requested = requested
        self.live = False
        self._vetoed = None
        self.gpu = None
        self.failure = None

    @property
    def device(self):
        return getattr(self.gpu, "renderer", None)

    def render(self, image, pose, settings, *, screen_transform=None, hair_alpha=None):
        from .pose_glasses import render_pose_glasses

        placement_failure = None
        if (
            self.requested != "cpu"
            and pose is not None
            and settings.opacity
            and self.failure is None
        ):
            if self.surface is None:
                self.failure = "No Qt OpenGL surface is available."
            else:
                try:
                    if self.gpu is None:
                        options = {"ear_fit": self.ear_fit} if self.ear_fit else {}
                        self.gpu = OpenGLEyewear(self.surface, **options)
                    result = self.gpu.render(
                        image,
                        pose,
                        settings,
                        screen_transform=screen_transform,
                        hair_alpha=hair_alpha,
                        pupil_margin=1.0 if self.live and self._vetoed == settings else 0.0,
                    )
                    self._vetoed = None
                    return result
                except EyewearPlacementError as exc:
                    if self.live:
                        # Re-entry needs one additional working pixel of clearance.
                        self._vetoed = settings
                        # A fit veto is not GPU failure. Avoid switching geometry
                        # between adjacent frames and keep the pupil guard.
                        return GlassesResult(
                            image,
                            np.zeros(image.shape[:2], np.float32),
                            None,
                            str(exc),
                            "Asset OpenGL glasses",
                        )
                    placement_failure = str(exc)
                except (
                    RuntimeError,
                    OSError,
                    ValueError,
                    TypeError,
                    OverflowError,
                    cv2.error,
                ) as exc:
                    self.failure = str(exc)
                    self.close()
        result = render_pose_glasses(image, pose, settings, screen_transform=screen_transform)
        reason = placement_failure or self.failure
        detail = f"{reason} Using procedural CPU glasses." if reason else None
        warning = " ".join(filter(None, (detail, result.warning))) or None
        return replace(result, warning=warning, renderer="Procedural CPU glasses")

    def close(self):
        if self.gpu is not None:
            self.gpu.close()
            self.gpu = None
