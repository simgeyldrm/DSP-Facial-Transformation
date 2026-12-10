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

from dsp_facial_studio.vision.head_pose import POSE_POINTS

from .catalog import get_glasses_preset
from .color import linear_to_srgb, srgb_to_linear
from .eyewear_mesh import NOSE_CONTACTS
from .glasses import GlassesFit, GlassesResult
from .pose_glasses import _CHEEKS, _FACE, _bridge_shadow, _pupils_visible, _temple_matte

_VERTEX = """
#version 330 core
layout(location=0) in vec3 at;
layout(location=1) in vec3 normal;
layout(location=2) in float material;
uniform mat4 pose;
uniform vec4 crop, intrinsics, fit;
uniform vec3 screenX, screenY;
out vec3 n, view;
out float rear, style;
void main() {
    vec3 p=at;
    if (material >= 0.) {
        p *= intrinsics.w;
        float hinge = smoothstep(-1., 7., p.z);
        p.x = p.x * fit.x + sign(p.x) * fit.y * hinge;
        p.yz += fit.zw * (1. - hinge);
    }
    vec3 camera = (pose * vec4(p,1.)).xyz;
    vec2 pixels = camera.xy / camera.z * intrinsics.x + intrinsics.yz;
    pixels = vec2(dot(screenX,vec3(pixels,1.)), dot(screenY,vec3(pixels,1.)));
    vec2 ndc = 2. * (pixels - crop.xy) / crop.zw - 1.;
    gl_Position = vec4(ndc.x * camera.z, -ndc.y * camera.z, 1.001 * camera.z - 2.001, camera.z);
    n = normalize(mat3(pose) * normal);
    view = -camera;
    rear = smoothstep(-1.1, 3., p.z);
    style = material;
}
"""
_FRAGMENT = """
#version 330 core
uniform sampler2D hair;
uniform vec4 crop;
in vec3 n, view;
in float rear, style;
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
        c=vec3(.045,.038,.032)*lambert+vec3(.31,.28,.25)*(.27*soft+.4*stripe);
    }
    vec2 uv=vec2(gl_FragCoord.x / (2.*crop.z), 1.-gl_FragCoord.y / (2.*crop.w));
    vec2 occluder=texture(hair, uv).rg;
    alpha *= 1. - .96 * max(rear * occluder.r, smoothstep(.72,.94,occluder.g));
    if (alpha < .005) discard;
    pixel=vec4(clamp(c,0.,1.)*alpha,alpha);
}
"""
_TRANSFORM = np.array(((1.0, 0, 0), (0, 1.0, 0)))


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


@lru_cache(1)
def load_assets():
    path = Path(__file__).with_name("assets") / "eyewear.npz"
    with np.load(path, allow_pickle=False) as data:
        assets = {}
        for name in ("acetate", "metal"):
            vertices = data[f"{name}_vertices"]
            pieces = [vertices[data[f"{name}_{part}"]] for part in ("solid", "lens")]
            assets[name] = parts = tuple(np.ascontiguousarray(piece) for piece in pieces)
            for piece in parts:
                piece.setflags(write=False)
    return assets


def _fit_vertices(points, tuning, scale):
    points = points * scale
    z = np.clip((points[:, 2] + 1) / 8, 0, 1)
    bend = z**2 * (3 - 2 * z)
    points[:, 0] = points[:, 0] * tuning[0] + np.sign(points[:, 0]) * tuning[1] * bend
    points[:, 1:] += (1 - bend[:, None]) * np.asarray(tuning[2:])
    return points


class OpenGLEyewear:
    """Own one lazy context and its buffers. Call render and close on the same lane."""

    def __init__(self, surface: QOffscreenSurface) -> None:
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
            self.vao = QOpenGLVertexArrayObject()
            if not self.vao.create():
                raise RuntimeError("OpenGL vertex array creation failed.")
            face = _FACE.reshape(-1, 3).astype(np.float32)
            face_vertices = np.column_stack(
                (face, np.ones_like(face), -np.ones(len(face), np.float32))
            )
            self.buffers["face"] = self._upload(face_vertices)
            self.bounds = {}
            for style, parts in load_assets().items():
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
        if not self.supersampled.isValid() or not self.resolve.isValid():
            raise RuntimeError("OpenGL eyewear framebuffer allocation failed.")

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
            p.setUniformValue(p.uniformLocation("pose"), QMatrix4x4(*matrix.flatten()))
            p.setUniformValue(
                p.uniformLocation("crop"), QVector4D(xs.start, ys.start, width, height)
            )
            p.setUniformValue(
                p.uniformLocation("intrinsics"),
                QVector4D(pose.camera[0, 0], *pose.camera[:2, 2], size),
            )
            p.setUniformValue(p.uniformLocation("fit"), QVector4D(*tuning))
            p.setUniformValue(p.uniformLocation("screenX"), QVector3D(*transform[0]))
            p.setUniformValue(p.uniformLocation("screenY"), QVector3D(*transform[1]))
            tex.bind(0)
            gl.glColorMask(False, False, False, False)
            self._draw("face")
            gl.glColorMask(True, True, True, True)
            gl.glEnable(0x0BE2)
            gl.glBlendFunc(1, 0x0303)
            self._draw(f"{style}/frame")
            self._draw(f"{style}/lens")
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

    def render(self, image, pose, settings, *, screen_transform=None, hair_alpha=None):
        style = "metal" if settings.preset_id == "glasses.gold-frame" else "acetate"
        transform = _TRANSFORM if screen_transform is None else screen_transform
        tuning = pose.eyewear_fit
        projected, depth = pose.project(
            _fit_vertices(self.bounds[style], tuning, settings.scale), transform
        )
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
        face_xy, _ = pose.project(_FACE.reshape(-1, 3), transform)
        skin = np.zeros(matte.shape, np.uint8)
        hull = cv2.convexHull(np.rint(face_xy - (x0, y0)).astype(np.int32))
        cv2.fillConvexPoly(skin, hull, 1)
        front = matte * skin if hair_alpha is not None else None
        layer = self._raster(style, roi, pose, transform, tuning, settings.scale, matte, front)
        coverage = layer[..., 3]
        if not coverage.any() or not _pupils_visible(coverage, roi, eye):
            raise EyewearPlacementError("Asset eyewear obstructs the eye region or is not visible.")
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

    def __init__(self, surface=None, *, requested="cpu"):
        self.surface = surface
        self.requested = requested
        self.gpu = None
        self.failure = None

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
                        self.gpu = OpenGLEyewear(self.surface)
                    return self.gpu.render(
                        image,
                        pose,
                        settings,
                        screen_transform=screen_transform,
                        hair_alpha=hair_alpha,
                    )
                except EyewearPlacementError as exc:
                    placement_failure = str(exc)
                except (RuntimeError, OSError, ValueError, TypeError, cv2.error) as exc:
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
