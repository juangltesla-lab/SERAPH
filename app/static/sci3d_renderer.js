/**
 * SERAPH Dynamic 3D Geometry Engine (Fase 4B · Sección 5).
 *
 * Motor compartido de Three.js (`seraph.sci3d.v1`) utilizado por Simulación 3D,
 * SERAPH CAD Studio y la Salida Holográfica Independiente:
 * - Construye `THREE.BufferGeometry` en tiempo de ejecución a partir de vértices,
 *   índices, normales, colores asociados a magnitudes físicas, líneas/trayectorias,
 *   campos vectoriales y sistemas de partículas 3D.
 * - Actualiza atributos (`position`, `normal`, `color`) in-place cuando la topología
 *   coincide, sin destruir ni reconstruir la escena al modificar parámetros.
 * - Interpolación temporal suave desacoplada entre la frecuencia de renderizado (RAF)
 *   y la frecuencia de integración numérica (frames verificados).
 */
import * as THREE from "./vendor/three/three.module.js";

export function disposeObject3D(root) {
  if (!root) return;
  root.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
    else if (obj.material) obj.material.dispose();
  });
}

function hashIndexArray(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return "0";
  let h = 2166136261 >>> 0;
  for (let i = 0; i < arr.length; i++) {
    h ^= (arr[i] | 0);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `${arr.length}:${h.toString(16)}`;
}

function meshMaterialSignature(g, hasColors) {
  const m = g?.material || {};
  const op = Number.isFinite(m.opacity) ? Number(m.opacity) : (Number.isFinite(g?.opacity) ? Number(g.opacity) : 1.0);
  return JSON.stringify([
    Boolean(hasColors),
    String(m.color || g?.color || "#38bdf8").toLowerCase(),
    Number.isFinite(m.roughness) ? Number(m.roughness) : 0.36,
    Number.isFinite(m.metalness) ? Number(m.metalness) : 0.22,
    Math.max(0.02, Math.min(1.0, op)),
    m.depth_write !== undefined ? (m.depth_write ? 1 : 0) : (op < 0.99 ? 0 : 1),
    m.double_sided === false ? 0 : 1,
    m.wireframe_overlay ? 1 : 0,
  ]);
}

function bodiesSignature(bodies) {
  if (!Array.isArray(bodies)) return "[]";
  return JSON.stringify(
    bodies.map((b) => [
      String(b?.name || ""),
      String(b?.color || "#fbbf24").toLowerCase(),
      Number(b?.radius) || 0.14,
    ])
  );
}

function buildMeshNode(g) {
  const geom = new THREE.BufferGeometry();
  const verts = new Float32Array(g.vertices || []);
  geom.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  if (Array.isArray(g.indices) && g.indices.length > 0) {
    geom.setIndex(g.indices);
  }
  if (Array.isArray(g.normals) && g.normals.length === verts.length) {
    geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(g.normals), 3));
  } else {
    geom.computeVertexNormals();
  }
  const hasColors = Array.isArray(g.colors) && g.colors.length === verts.length;
  if (hasColors) {
    geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(g.colors), 3));
  }
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const matSpec = g.material || {};
  const rawOpacity = Number.isFinite(matSpec.opacity)
    ? Math.max(0.02, Math.min(1.0, Number(matSpec.opacity)))
    : (Number.isFinite(g.opacity) ? Math.max(0.02, Math.min(1.0, Number(g.opacity))) : 1.0);
  const isTransparent = rawOpacity < 0.99;
  const depthWriteVal = matSpec.depth_write !== undefined ? Boolean(matSpec.depth_write) : !isTransparent;
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: hasColors,
    color: hasColors ? 0xffffff : new THREE.Color(matSpec.color || g.color || "#38bdf8"),
    roughness: Number.isFinite(matSpec.roughness) ? matSpec.roughness : 0.36,
    metalness: Number.isFinite(matSpec.metalness) ? matSpec.metalness : 0.22,
    transparent: isTransparent,
    opacity: rawOpacity,
    depthWrite: depthWriteVal,
    side: matSpec.double_sided === false ? THREE.FrontSide : THREE.DoubleSide,
  });

  const holder = new THREE.Group();
  holder.name = String(g.id || "mesh");
  holder.userData = {
    sciId: g.id,
    kind: "mesh",
    name: g.name || g.id,
    baseOffset: Array.isArray(g.explode_vec) ? g.explode_vec : [0, 0, 0],
    frames: Array.isArray(g.frames) ? g.frames : [],
    vertexCount: verts.length / 3,
    indexCount: Array.isArray(g.indices) ? g.indices.length : 0,
    indicesHash: hashIndexArray(g.indices),
    hasColors,
    materialSig: meshMaterialSignature(g, hasColors),
  };

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = `${holder.name}__solid`;
  mesh.renderOrder = isTransparent ? 2 : 0;
  mesh.userData._origMat = {
    opacity: mat.opacity,
    transparent: mat.transparent,
    depthWrite: mat.depthWrite,
    renderOrder: mesh.renderOrder,
    wireframe: Boolean(mat.wireframe),
    hasWireOverlay: Boolean(matSpec.wireframe_overlay),
    baseColor: matSpec.color || g.color || "#38bdf8",
    hasVertexColors: hasColors,
  };
  holder.add(mesh);

  if (matSpec.wireframe_overlay) {
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x0b1620,
      wireframe: true,
      transparent: true,
      opacity: Math.min(0.22, rawOpacity * 0.38),
      depthWrite: false,
    });
    const wire = new THREE.Mesh(geom, wireMat);
    wire.scale.setScalar(1.002);
    wire.renderOrder = isTransparent ? 3 : 1;
    wire.name = `${holder.name}__wire`;
    holder.add(wire);
  }
  return holder;
}

function buildLineNode(g) {
  const geom = new THREE.BufferGeometry();
  const verts = new Float32Array(g.vertices || []);
  geom.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  const op = Number.isFinite(g.opacity)
    ? Math.max(0.02, Math.min(1.0, Number(g.opacity)))
    : (Number.isFinite(g.material?.opacity) ? Math.max(0.02, Math.min(1.0, Number(g.material.opacity))) : 0.94);
  const mat = new THREE.LineBasicMaterial({
    color: new THREE.Color(g.color || "#38bdf8"),
    transparent: op < 0.99,
    opacity: op,
  });
  const line = new THREE.Line(geom, mat);
  line.name = String(g.id || "line");
  if (/^link_[012]$/.test(line.name) && verts.length===6 && g.frames?.length) {
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(.056,.064,1,18),
      new THREE.MeshStandardMaterial({color:mat.color,emissive:mat.color,emissiveIntensity:.24,metalness:.25,roughness:.36}));
    line.add(rod);
    const a=new THREE.Vector3(), b=new THREE.Vector3(), y=new THREE.Vector3(0,1,0);
    line.userData.updateRod = () => {
      a.fromArray(verts); b.fromArray(verts,3);
      rod.position.lerpVectors(a,b,.5);
      rod.scale.y = b.sub(a).length();
      rod.quaternion.setFromUnitVectors(y,b.normalize());
    };
    line.userData.updateRod();
  }
  line.userData = {
    ...line.userData,
    sciId: g.id,
    kind: "line",
    name: g.name || g.id,
    vertexCount: verts.length / 3,
    materialSig: `${String(g.color || "#38bdf8").toLowerCase()}|${op}`,
    frames: Array.isArray(g.frames) ? g.frames : [],
  };
  return line;
}

function buildLineSegmentsNode(g) {
  const geom = new THREE.BufferGeometry();
  const verts = new Float32Array(g.vertices || []);
  geom.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  const op = Number.isFinite(g.opacity)
    ? Math.max(0.02, Math.min(1.0, Number(g.opacity)))
    : (Number.isFinite(g.material?.opacity) ? Math.max(0.02, Math.min(1.0, Number(g.material.opacity))) : 0.90);
  const mat = new THREE.LineBasicMaterial({
    color: new THREE.Color(g.color || "#fbbf24"),
    transparent: op < 0.99,
    opacity: op,
  });
  const segs = new THREE.LineSegments(geom, mat);
  segs.name = String(g.id || "line_segments");
  segs.userData = {
    sciId: g.id,
    kind: "line_segments",
    name: g.name || g.id,
    vertexCount: verts.length / 3,
    materialSig: `${String(g.color || "#fbbf24").toLowerCase()}|${op}`,
  };
  return segs;
}

function buildPointsNode(g) {
  const grp = new THREE.Group();
  grp.name = String(g.id || "points");
  grp.userData = { sciId: g.id, kind: "points", name: g.name || g.id };
  const pts = Array.isArray(g.points) ? g.points : [];
  for (const p of pts) {
    if (!Array.isArray(p.pos) || p.pos.length < 3) continue;
    const rad = Math.max(0.04, Math.min(2.0, Number(p.radius) || 0.1));
    const op = Number.isFinite(p.opacity)
      ? Math.max(0.02, Math.min(1.0, Number(p.opacity)))
      : (Number.isFinite(g.opacity) ? Math.max(0.02, Math.min(1.0, Number(g.opacity))) : 1.0);
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(p.color || g.color || "#fbbf24"),
      emissive: new THREE.Color(p.color || g.color || "#fbbf24"),
      emissiveIntensity: 0.45,
      roughness: 0.22,
      transparent: op < 0.99,
      opacity: op,
      depthWrite: op >= 0.99,
    });
    const sp = new THREE.Mesh(new THREE.SphereGeometry(rad, 16, 12), mat);
    sp.position.set(p.pos[0], p.pos[1], p.pos[2]);
    grp.add(sp);
  }
  return grp;
}

function buildVectorsNode(g) {
  const grp = new THREE.Group();
  grp.name = String(g.id || "vectors");
  grp.userData = { sciId: g.id, kind: "vectors", name: g.name || g.id };
  const defaultHex = new THREE.Color(g.color || "#38bdf8").getHex();
  const arr = Array.isArray(g.vectors) ? g.vectors : [];
  for (const v of arr) {
    if (!Array.isArray(v.origin) || !Array.isArray(v.dir)) continue;
    const dir = new THREE.Vector3(v.dir[0], v.dir[1], v.dir[2]);
    const len = dir.length();
    if (len < 1e-4) continue;
    const origin = new THREE.Vector3(v.origin[0], v.origin[1], v.origin[2]);
    const colorHex = v.color ? new THREE.Color(v.color).getHex() : defaultHex;
    const arrow = new THREE.ArrowHelper(dir.normalize(), origin, len, colorHex, Math.min(0.18, len * 0.32), Math.min(0.10, len * 0.2));
    grp.add(arrow);
  }
  return grp;
}

function buildParticlesNode(g) {
  const grp = new THREE.Group();
  grp.name = String(g.id || "particles");
  const bodies = Array.isArray(g.bodies) ? g.bodies : [];
  const frames = Array.isArray(g.frames) ? g.frames : [];
  const spheres = [];
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    const r = Math.max(0.06, Math.min(0.45, Number(b.radius) || 0.14));
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(b.color || "#fbbf24"),
      emissive: new THREE.Color(b.color || "#fbbf24"),
      emissiveIntensity: 0.35,
      roughness: 0.25,
      metalness: 0.2,
    });
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 16), mat);
    sphere.name = b.name || `body_${i}`;
    if (frames[0]?.positions?.[i]) {
      const p = frames[0].positions[i];
      sphere.position.set(p[0], p[1], p[2]);
    }
    grp.add(sphere);
    spheres.push(sphere);
  }
  grp.userData = {
    sciId: g.id,
    kind: "particles",
    name: g.name || g.id,
    frames,
    spheres,
    bodiesSig: bodiesSignature(bodies),
  };
  return grp;
}

/**
 * Construye o actualiza in-place un grupo Three.js a partir de un payload `seraph.sci3d.v1`.
 * Reconstruye buffers automáticamente si cambian índices, número de puntos, materiales,
 * colores por vértice, cuerpos de partículas o conjunto de geometrías.
 * Retorna `{ group, updatedInPlace, rebuiltReason }`.
 */
export function buildOrUpdateDynamicGroup(existingGroup, payload) {
  const geometries = Array.isArray(payload?.geometries) ? payload.geometries : [];
  let rebuiltReason = null;

  if (!existingGroup) {
    rebuiltReason = "initial_build";
  } else if (existingGroup.userData?.sceneId !== payload?.scene_id) {
    rebuiltReason = "scene_changed";
  } else if (existingGroup.children.length !== geometries.length) {
    rebuiltReason = "geometry_set_changed";
  } else {
    for (let i = 0; i < geometries.length; i++) {
      const g = geometries[i];
      const child = existingGroup.children[i];
      if (!child || child.userData?.sciId !== g.id || child.userData?.kind !== g.kind) {
        rebuiltReason = "geometry_set_changed";
        break;
      }
      if (g.kind === "mesh") {
        const vCount = (g.vertices?.length || 0) / 3;
        const iCount = g.indices?.length || 0;
        const idxHash = hashIndexArray(g.indices);
        const hasColors = Array.isArray(g.colors) && g.colors.length === (g.vertices?.length || 0);
        const matSig = meshMaterialSignature(g, hasColors);
        if (child.userData.vertexCount !== vCount) {
          rebuiltReason = "vertex_count_changed";
          break;
        }
        if (child.userData.indexCount !== iCount || child.userData.indicesHash !== idxHash) {
          rebuiltReason = "indices_changed";
          break;
        }
        if (child.userData.hasColors !== hasColors || child.userData.materialSig !== matSig) {
          rebuiltReason = "material_changed";
          break;
        }
      } else if (g.kind === "line" || g.kind === "line_segments") {
        const vCount = (g.vertices?.length || 0) / 3;
        const op = Number.isFinite(g.opacity)
          ? Math.max(0.02, Math.min(1.0, Number(g.opacity)))
          : (Number.isFinite(g.material?.opacity) ? Math.max(0.02, Math.min(1.0, Number(g.material.opacity))) : (g.kind === "line" ? 0.94 : 0.90));
        const matSig = `${String(g.color || (g.kind === "line" ? "#38bdf8" : "#fbbf24")).toLowerCase()}|${op}`;
        if (child.userData.vertexCount !== vCount) {
          rebuiltReason = "vertex_count_changed";
          break;
        }
        if (child.userData.materialSig !== matSig) {
          rebuiltReason = "material_changed";
          break;
        }
      } else if (g.kind === "particles") {
        if (child.userData.bodiesSig !== bodiesSignature(g.bodies)) {
          rebuiltReason = "particles_changed";
          break;
        }
      } else if (g.kind === "vectors" || g.kind === "points") {
        rebuiltReason = `${g.kind}_changed`;
        break;
      }
    }

    if (!rebuiltReason) {
      for (let i = 0; i < geometries.length; i++) {
        const g = geometries[i];
        const child = existingGroup.children[i];
        if (g.kind === "mesh") {
          const solid = child.children.find((c) => c.isMesh && String(c.name).endsWith("__solid")) || child.children[0];
          const geom = solid?.geometry;
          if (geom) {
            const posAttr = geom.getAttribute("position");
            if (posAttr && g.vertices) {
              posAttr.array.set(g.vertices);
              posAttr.needsUpdate = true;
            }
            const normAttr = geom.getAttribute("normal");
            if (normAttr && g.normals && g.normals.length === normAttr.array.length) {
              normAttr.array.set(g.normals);
              normAttr.needsUpdate = true;
            } else {
              geom.computeVertexNormals();
            }
            const colAttr = geom.getAttribute("color");
            if (colAttr && g.colors && g.colors.length === colAttr.array.length) {
              colAttr.array.set(g.colors);
              colAttr.needsUpdate = true;
            }
            geom.computeBoundingBox();
            geom.computeBoundingSphere();
          }
          child.userData.frames = Array.isArray(g.frames) ? g.frames : [];
        } else if (g.kind === "line" || g.kind === "line_segments") {
          const posAttr = child.geometry?.getAttribute?.("position");
          if (posAttr && g.vertices && g.vertices.length === posAttr.array.length) {
            posAttr.array.set(g.vertices);
            posAttr.needsUpdate = true;
            child.geometry.computeBoundingBox();
            child.geometry.computeBoundingSphere();
          }
          if (g.kind === "line") {
            child.userData.frames = Array.isArray(g.frames) ? g.frames : [];
          }
        } else if (g.kind === "particles") {
          child.userData.frames = Array.isArray(g.frames) ? g.frames : [];
          const f0 = child.userData.frames[0];
          const spheres = child.userData.spheres || [];
          if (f0?.positions) {
            for (let k = 0; k < spheres.length; k++) {
              const p = f0.positions[k];
              if (p) spheres[k].position.set(p[0], p[1], p[2]);
            }
          }
        }
      }
      existingGroup.userData.revision = payload?.revision || 1;
      return { group: existingGroup, updatedInPlace: true, rebuiltReason: null };
    }
  }

  const root = new THREE.Group();
  root.userData = {
    sceneId: payload?.scene_id || "",
    revision: payload?.revision || 1,
    schema: payload?.schema_version || "seraph.sci3d.v1",
    rebuiltReason,
  };
  for (const g of geometries) {
    if (g.kind === "mesh") root.add(buildMeshNode(g));
    else if (g.kind === "line") root.add(buildLineNode(g));
    else if (g.kind === "line_segments") root.add(buildLineSegmentsNode(g));
    else if (g.kind === "points") root.add(buildPointsNode(g));
    else if (g.kind === "vectors") root.add(buildVectorsNode(g));
    else if (g.kind === "particles") root.add(buildParticlesNode(g));
  }
  if (payload?.representation_mode) {
    applyRepresentationMode(root, payload.representation_mode);
  }
  return { group: root, updatedInPlace: false, rebuiltReason };
}

const VALID_REP_MODES = new Set(["solid", "wireframe", "points", "lines", "transparent"]);

/**
 * Cambia dinámicamente el modo de representación visual de todas las mallas del grupo
 * (`solid` | `wireframe` | `points` | `lines` | `transparent`) in-place, conservando
 * trayectorias, partículas, vectores y geometría original.
 */
export function applyRepresentationMode(group, mode = "solid") {
  if (!group) return "solid";
  const m = VALID_REP_MODES.has(String(mode || "").toLowerCase()) ? String(mode).toLowerCase() : "solid";
  if (group.userData) group.userData.representationMode = m;

  for (const child of group.children) {
    if (child.userData?.kind !== "mesh") continue;
    const solid = child.children.find((c) => c.isMesh && String(c.name).endsWith("__solid")) || child.children[0];
    if (!solid || !solid.isMesh || !solid.geometry || !solid.material) continue;
    const wire = child.children.find((c) => String(c.name).endsWith("__wire")) || null;
    let pts = child.children.find((c) => String(c.name).endsWith("__pts")) || null;
    let edges = child.children.find((c) => String(c.name).endsWith("__edges")) || null;

    const orig = solid.userData._origMat || {
      opacity: solid.material.opacity ?? 1.0,
      transparent: Boolean(solid.material.transparent),
      depthWrite: solid.material.depthWrite !== false,
      wireframe: Boolean(solid.material.wireframe),
      hasWireOverlay: Boolean(wire),
      baseColor: "#38bdf8",
      hasVertexColors: Boolean(solid.geometry.getAttribute?.("color")),
    };
    solid.userData._origMat = orig;

    if (m === "solid") {
      solid.visible = true;
      solid.material.wireframe = false;
      solid.material.transparent = orig.transparent;
      solid.material.opacity = orig.opacity;
      solid.material.depthWrite = orig.depthWrite;
      solid.renderOrder = orig.renderOrder ?? (orig.transparent ? 2 : 0);
      solid.material.needsUpdate = true;
      if (wire) wire.visible = orig.hasWireOverlay;
      if (pts) pts.visible = false;
      if (edges) edges.visible = false;
    } else if (m === "wireframe") {
      solid.visible = true;
      solid.material.wireframe = true;
      solid.material.transparent = orig.transparent;
      solid.material.opacity = orig.opacity;
      solid.material.depthWrite = orig.depthWrite;
      solid.renderOrder = orig.renderOrder ?? 0;
      solid.material.needsUpdate = true;
      if (wire) wire.visible = false;
      if (pts) pts.visible = false;
      if (edges) edges.visible = false;
    } else if (m === "transparent") {
      solid.visible = true;
      solid.material.wireframe = false;
      solid.material.transparent = true;
      solid.material.opacity = Math.min(orig.opacity, 0.34);
      solid.material.depthWrite = false;
      solid.renderOrder = 2;
      solid.material.needsUpdate = true;
      if (wire) wire.visible = true;
      if (pts) pts.visible = false;
      if (edges) edges.visible = false;
    } else if (m === "points") {
      solid.visible = false;
      if (wire) wire.visible = false;
      if (edges) edges.visible = false;
      if (!pts) {
        if (!solid.geometry.boundingSphere) solid.geometry.computeBoundingSphere();
        const bsR = solid.geometry.boundingSphere?.radius || 2.0;
        const pMat = new THREE.PointsMaterial({
          size: Math.max(0.05, Math.min(1.2, bsR * 0.022)),
          vertexColors: orig.hasVertexColors,
          color: orig.hasVertexColors ? 0xffffff : new THREE.Color(orig.baseColor),
          transparent: true,
          opacity: Math.min(0.94, orig.opacity),
        });
        pts = new THREE.Points(solid.geometry, pMat);
        pts.name = `${child.name}__pts`;
        child.add(pts);
      }
      pts.visible = true;
    } else if (m === "lines") {
      solid.visible = false;
      if (wire) wire.visible = false;
      if (pts) pts.visible = false;
      if (!edges) {
        const eGeom = new THREE.EdgesGeometry(solid.geometry, 14);
        const eMat = new THREE.LineBasicMaterial({
          color: new THREE.Color(orig.baseColor || "#38bdf8"),
          transparent: true,
          opacity: Math.min(0.88, orig.opacity),
        });
        edges = new THREE.LineSegments(eGeom, eMat);
        edges.name = `${child.name}__edges`;
        child.add(edges);
      }
      edges.visible = true;
    }
  }
  return m;
}

/**
 * Interpola suavemente estados temporales (superficies animadas y partículas 3D)
 * para cualquier instante normalizado `u ∈ [0, 1]` sin alterar el cálculo físico.
 */
export function applyTemporalInterpolation(group, uNorm) {
  if (!group) return false;
  const u = Math.max(0, Math.min(1, Number(uNorm) || 0));
  let updated = false;

  for (const child of group.children) {
    const frames = child.userData?.frames;
    if (!Array.isArray(frames) || frames.length < 2) continue;
    const fPos = u * (frames.length - 1);
    const i0 = Math.min(frames.length - 1, Math.floor(fPos));
    const i1 = Math.min(frames.length - 1, i0 + 1);
    const alpha = fPos - i0;
    const f0 = frames[i0];
    const f1 = frames[i1];

    if (child.userData.kind === "mesh" && Array.isArray(f0.positions) && Array.isArray(f1.positions)) {
      const solid = child.children[0];
      const geom = solid?.geometry;
      const posAttr = geom?.getAttribute?.("position");
      const colAttr = geom?.getAttribute?.("color");
      if (posAttr && f0.positions.length === posAttr.array.length) {
        for (let k = 0; k < posAttr.array.length; k++) {
          posAttr.array[k] = f0.positions[k] + (f1.positions[k] - f0.positions[k]) * alpha;
        }
        posAttr.needsUpdate = true;
        geom.computeVertexNormals();
        if (colAttr && Array.isArray(f0.colors) && Array.isArray(f1.colors) && f0.colors.length === colAttr.array.length) {
          for (let k = 0; k < colAttr.array.length; k++) {
            colAttr.array[k] = f0.colors[k] + (f1.colors[k] - f0.colors[k]) * alpha;
          }
          colAttr.needsUpdate = true;
        }
        updated = true;
      }
    } else if (child.userData.kind === "mesh" && Array.isArray(f0.y) && Array.isArray(f1.y)) {
      const solid = child.children[0];
      const geom = solid?.geometry;
      const posAttr = geom?.getAttribute?.("position");
      const colAttr = geom?.getAttribute?.("color");
      if (posAttr && f0.y.length === posAttr.count) {
        for (let k = 0; k < posAttr.count; k++) {
          const yVal = f0.y[k] + (f1.y[k] - f0.y[k]) * alpha;
          posAttr.setY(k, yVal);
        }
        posAttr.needsUpdate = true;
        geom.computeVertexNormals();
        if (colAttr && Array.isArray(f0.colors) && Array.isArray(f1.colors) && f0.colors.length === colAttr.array.length) {
          for (let k = 0; k < colAttr.array.length; k++) {
            colAttr.array[k] = f0.colors[k] + (f1.colors[k] - f0.colors[k]) * alpha;
          }
          colAttr.needsUpdate = true;
        }
        updated = true;
      }
    } else if (child.userData.kind === "line" && Array.isArray(f0.positions) && Array.isArray(f1.positions)) {
      const attr = child.geometry?.getAttribute("position");
      if (attr && attr.array.length === f0.positions.length && attr.array.length === f1.positions.length) {
        for (let k = 0; k < attr.array.length; k++) attr.array[k] = f0.positions[k]*(1-alpha) + f1.positions[k]*alpha;
        attr.needsUpdate = true;
        child.geometry.computeBoundingSphere();
        child.userData.updateRod?.();
        updated = true;
      }
    } else if (child.userData.kind === "particles" && Array.isArray(child.userData.spheres)) {
      const spheres = child.userData.spheres;
      const p0 = f0.positions || [];
      const p1 = f1.positions || [];
      for (let bi = 0; bi < spheres.length; bi++) {
        if (!p0[bi] || !p1[bi]) continue;
        spheres[bi].position.set(
          p0[bi][0] + (p1[bi][0] - p0[bi][0]) * alpha,
          p0[bi][1] + (p1[bi][1] - p0[bi][1]) * alpha,
          p0[bi][2] + (p1[bi][2] - p0[bi][2]) * alpha
        );
      }
      updated = true;
    }
  }
  return updated;
}

/** Aplica desplazamiento de vista explosionada para ensamblajes CAD sin recrear mallas. */
export function applyExplodeFactor(group, factor = 0) {
  if (!group) return;
  const f = Math.max(0, Math.min(2.5, Number(factor) || 0));
  for (const child of group.children) {
    const vec = child.userData?.baseOffset;
    if (Array.isArray(vec) && vec.length === 3) {
      child.position.set(vec[0] * f, vec[1] * f, vec[2] * f);
    }
  }
}

/**
 * Calcula encuadre automático, planos de recorte (near/far) y límites de órbita/paneo
 * estrictamente ajustados a la caja envolvente real de la escena 3D sin distorsionar coordenadas.
 */
export function computeCameraFraming(targetObjOrBounds, { fovDeg = 44, aspect = 16 / 10 } = {}) {
  const box = new THREE.Box3();
  if (targetObjOrBounds && typeof targetObjOrBounds.isObject3D !== "undefined") {
    targetObjOrBounds.updateMatrixWorld(true);
    box.setFromObject(targetObjOrBounds);
  } else if (Array.isArray(targetObjOrBounds?.min) && Array.isArray(targetObjOrBounds?.max)) {
    box.min.set(
      Number(targetObjOrBounds.min[0]) || 0,
      Number(targetObjOrBounds.min[1]) || 0,
      Number(targetObjOrBounds.min[2]) || 0
    );
    box.max.set(
      Number(targetObjOrBounds.max[0]) || 0,
      Number(targetObjOrBounds.max[1]) || 0,
      Number(targetObjOrBounds.max[2]) || 0
    );
  }

  const center = new THREE.Vector3(0, 0, 0);
  const size = new THREE.Vector3(4, 4, 4);
  let radius = 2.5;

  if (!box.isEmpty() && Number.isFinite(box.min.x) && Number.isFinite(box.max.x)) {
    box.getCenter(center);
    box.getSize(size);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    radius = Math.max(0.15, Number.isFinite(sphere.radius) ? sphere.radius : 2.5);
  } else {
    box.min.set(-2, -2, -2);
    box.max.set(2, 2, 2);
  }

  const safeFov = Math.max(15, Math.min(110, Number(fovDeg) || 44));
  const safeAspect = Math.max(0.45, Math.min(4.0, Number(aspect) || 1.6));
  const vHalf = ((safeFov * Math.PI) / 180) * 0.5;
  const hHalf = Math.atan(Math.tan(vHalf) * safeAspect);
  const fitHalf = Math.max(0.12, Math.min(vHalf, hHalf));

  const distance = Math.max(radius * 1.65, (radius / Math.sin(fitHalf)) * 1.32);
  const viewDir = new THREE.Vector3(0.62, 0.48, 0.62).normalize();
  const cameraPosition = center.clone().addScaledVector(viewDir, distance);

  const far = Math.max(120, distance + radius * 28, radius * 60);
  let near = Math.max(0.002, Math.min(0.5, Math.min(radius * 0.005, distance * 0.0025)));
  // Mantener relación far/near <= 5e5 para preservar precisión del depth-buffer de 24 bits
  if (far / near > 5e5) {
    near = far / 5e5;
  }

  const minDistance = Math.max(near * 4.0, radius * 0.35);
  const maxDistance = Math.max(distance * 4.5, radius * 18.0);
  const maxPanRadius = Math.max(14.0, radius * 8.0);
  const rawGrid = Math.max(4, radius * 2.6);
  const pow10 = Math.pow(10, Math.floor(Math.log10(rawGrid)));
  const gridSize = Math.ceil(rawGrid / pow10) * pow10;
  const gridY = box.min.y - Math.max(0.08, radius * 0.08);
  const axesSize = Math.max(1.0, radius * 1.15);

  return {
    center: [center.x, center.y, center.z],
    size: [size.x, size.y, size.z],
    min: [box.min.x, box.min.y, box.min.z],
    max: [box.max.x, box.max.y, box.max.z],
    radius,
    distance,
    cameraPosition: [cameraPosition.x, cameraPosition.y, cameraPosition.z],
    near,
    far,
    minDistance,
    maxDistance,
    maxPanRadius,
    gridSize,
    gridY,
    axesSize,
  };
}
