/* ==========================================================================
   HoloDeck 3D Holographic Stage & Avatar Engine (Three.js r128)
   - 100% Offline, zero external CDN dependencies
   - Thermal-friendly FPS cap (30 / 45 / 60, default 45) & pixelRatio <= 1.5
   - Articulated wireframe/hologram humanoid rig + built-in offline GLB/VRM loader
   - Floating left-side holographic desk + live CanvasTexture code terminal
   - 7-state animation machine:
       IDLE | LISTENING | THINKING | WALK_TO_DESK | TYPING | DRAG_PANEL | TALKING
   ========================================================================== */
(function (global) {
  "use strict";

  const THREE = global.THREE;

  const VALID_STATES = [
    "IDLE",
    "LISTENING",
    "THINKING",
    "WALK_TO_DESK",
    "TYPING",
    "DRAG_PANEL",
    "TALKING",
  ];

  const SYNTHETIC_CODE_LINES = [
    "$ holodeck --dispatch tool_matrix --secure",
    "import { telemetry, allowlist } from 'holo/core';",
    "const stream = await agent.connect('ws://127.0.0.1:8080');",
    "[OK] Sandbox policy verified: shell=False",
    "async function execSafe(cmdId) { return allowlist.run(cmdId); }",
    "INFO :: Decoding neural tool schema (steps <= 5)...",
    "const panel = composeHoloCard({ mode: 'center_stage' });",
    "METRICS :: gpu_cap=45fps thermal=nominal mem=ok",
    "STREAM :: stdout -> holographic_buffer [SYNC]",
    "RENDER :: emitter_tether.project(avatar.rightHand, stage);",
    "DONE :: payload ready for projection.",
  ];

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function damp(current, target, lambda, dt) {
    return lerp(current, target, 1 - Math.exp(-lambda * dt));
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function createGlowTexture(innerRgba, midRgba) {
    const size = 128;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");
    const grad = ctx.createRadialGradient(
      size / 2,
      size / 2,
      2,
      size / 2,
      size / 2,
      size / 2
    );
    grad.addColorStop(0, innerRgba);
    grad.addColorStop(0.38, midRgba);
    grad.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    return tex;
  }

  /* ------------------------------------------------------------------------
     Minimal Self-Contained Offline GLB / VRM Binary Loader (Three.js r128)
     Supports glTF 2.0 binary (.glb & .vrm): scenes, node hierarchy, TRS &
     matrices, indexed & non-indexed meshes, interleaved byteStride, normals,
     UVs, embedded baseColor textures, and morph targets for lip-sync!
     ------------------------------------------------------------------------ */
  const COMPONENT_ARRAY = {
    5120: Int8Array,
    5121: Uint8Array,
    5122: Int16Array,
    5123: Uint16Array,
    5125: Uint32Array,
    5126: Float32Array,
  };
  const COMPONENT_BYTES = {
    5120: 1,
    5121: 1,
    5122: 2,
    5123: 2,
    5125: 4,
    5126: 4,
  };
  const TYPE_COMPONENTS = {
    SCALAR: 1,
    VEC2: 2,
    VEC3: 3,
    VEC4: 4,
    MAT2: 4,
    MAT3: 9,
    MAT4: 16,
  };

  function parseGLBArrayBuffer(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength < 20) {
      throw new Error("File is too small to be a valid GLB/VRM.");
    }
    const header = new DataView(arrayBuffer, 0, 12);
    const magic = header.getUint32(0, true);
    const version = header.getUint32(4, true);
    if (magic !== 0x46546c67) {
      throw new Error("Invalid GLB/VRM header (expected binary glTF 2.0 magic).");
    }
    if (version !== 2) {
      throw new Error("Unsupported glTF version: " + version);
    }

    let offset = 12;
    let gltfJson = null;
    let binBuffer = null;

    while (offset + 8 <= arrayBuffer.byteLength) {
      const chunkView = new DataView(arrayBuffer, offset, 8);
      const chunkLen = chunkView.getUint32(0, true);
      const chunkType = chunkView.getUint32(4, true);
      offset += 8;
      if (offset + chunkLen > arrayBuffer.byteLength) break;

      if (chunkType === 0x4e4f534a) {
        const bytes = new Uint8Array(arrayBuffer, offset, chunkLen);
        const text = new TextDecoder("utf-8").decode(bytes);
        gltfJson = JSON.parse(text);
      } else if (chunkType === 0x004e4942) {
        binBuffer = arrayBuffer.slice(offset, offset + chunkLen);
      }
      offset += chunkLen;
    }

    if (!gltfJson) {
      throw new Error("GLB/VRM missing JSON chunk.");
    }
    if (!binBuffer) {
      binBuffer = new ArrayBuffer(0);
    }

    const blobUrls = [];
    const textureCache = new Map();
    const texLoader = new THREE.TextureLoader();

    function getTexture(texIndex) {
      if (texIndex === undefined || !gltfJson.textures || !gltfJson.textures[texIndex]) {
        return null;
      }
      if (textureCache.has(texIndex)) return textureCache.get(texIndex);

      const texDef = gltfJson.textures[texIndex];
      const imgDef = gltfJson.images && gltfJson.images[texDef.source];
      if (!imgDef) return null;

      let url = null;
      if (imgDef.bufferView !== undefined && gltfJson.bufferViews) {
        const bv = gltfJson.bufferViews[imgDef.bufferView];
        const slice = new Uint8Array(binBuffer, bv.byteOffset || 0, bv.byteLength);
        const blob = new Blob([slice], { type: imgDef.mimeType || "image/png" });
        url = URL.createObjectURL(blob);
        blobUrls.push(url);
      } else if (imgDef.uri && imgDef.uri.startsWith("data:")) {
        url = imgDef.uri;
      }

      if (!url) return null;
      const tex = texLoader.load(url);
      tex.flipY = false;
      tex.encoding = THREE.sRGBEncoding;
      textureCache.set(texIndex, tex);
      return tex;
    }

    function readAccessor(accessorIndex) {
      const acc = gltfJson.accessors[accessorIndex];
      if (!acc) return null;
      const numComps = TYPE_COMPONENTS[acc.type] || 1;
      const Ctor = COMPONENT_ARRAY[acc.componentType] || Float32Array;
      const compBytes = COMPONENT_BYTES[acc.componentType] || 4;
      const count = acc.count || 0;

      if (acc.bufferView === undefined) {
        return {
          array: new Ctor(count * numComps),
          itemSize: numComps,
          normalized: !!acc.normalized,
        };
      }

      const bv = gltfJson.bufferViews[acc.bufferView];
      const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const byteStride = bv.byteStride || 0;
      const elementBytes = numComps * compBytes;

      let out;
      if (!byteStride || byteStride === elementBytes) {
        if (byteOffset % compBytes === 0) {
          out = new Ctor(binBuffer, byteOffset, count * numComps);
        } else {
          const copy = binBuffer.slice(byteOffset, byteOffset + count * elementBytes);
          out = new Ctor(copy);
        }
      } else {
        out = new Ctor(count * numComps);
        const dv = new DataView(binBuffer);
        for (let i = 0; i < count; i++) {
          const base = byteOffset + i * byteStride;
          for (let c = 0; c < numComps; c++) {
            const p = base + c * compBytes;
            let val = 0;
            switch (acc.componentType) {
              case 5120: val = dv.getInt8(p); break;
              case 5121: val = dv.getUint8(p); break;
              case 5122: val = dv.getInt16(p, true); break;
              case 5123: val = dv.getUint16(p, true); break;
              case 5125: val = dv.getUint32(p, true); break;
              case 5126: val = dv.getFloat32(p, true); break;
            }
            out[i * numComps + c] = val;
          }
        }
      }

      return { array: out, itemSize: numComps, normalized: !!acc.normalized };
    }

    const materialCache = new Map();
    function getMaterial(matIndex) {
      if (matIndex === undefined || !gltfJson.materials || !gltfJson.materials[matIndex]) {
        return new THREE.MeshStandardMaterial({
          color: 0x00e5ff,
          emissive: 0x004466,
          emissiveIntensity: 0.45,
          roughness: 0.35,
          metalness: 0.25,
          transparent: true,
          opacity: 0.9,
          side: THREE.DoubleSide,
        });
      }
      if (materialCache.has(matIndex)) return materialCache.get(matIndex);

      const m = gltfJson.materials[matIndex];
      const pbr = m.pbrMetallicRoughness || {};
      const color = new THREE.Color(0x7beeff);
      let opacity = 0.94;
      if (Array.isArray(pbr.baseColorFactor)) {
        color.setRGB(pbr.baseColorFactor[0], pbr.baseColorFactor[1], pbr.baseColorFactor[2]);
        opacity = pbr.baseColorFactor[3] !== undefined ? pbr.baseColorFactor[3] : 1;
      }

      const map = pbr.baseColorTexture ? getTexture(pbr.baseColorTexture.index) : null;
      const mat = new THREE.MeshStandardMaterial({
        color: color,
        map: map,
        emissive: new THREE.Color(0x003344),
        emissiveIntensity: 0.3,
        roughness: pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.6,
        metalness: pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.15,
        transparent: m.alphaMode === "BLEND" || opacity < 0.99,
        opacity: opacity,
        alphaTest: m.alphaMode === "MASK" ? (m.alphaCutoff !== undefined ? m.alphaCutoff : 0.5) : 0,
        side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      });
      materialCache.set(matIndex, mat);
      return mat;
    }

    const mouthMorphBindings = [];

    function buildMesh(meshIndex) {
      const meshDef = gltfJson.meshes && gltfJson.meshes[meshIndex];
      if (!meshDef) return new THREE.Group();
      const group = new THREE.Group();
      group.name = meshDef.name || "mesh_" + meshIndex;

      const targetNames = (meshDef.extras && meshDef.extras.targetNames) || [];

      for (const prim of meshDef.primitives || []) {
        if (prim.mode !== undefined && prim.mode !== 4) continue;
        const attrs = prim.attributes || {};
        if (attrs.POSITION === undefined) continue;

        const geom = new THREE.BufferGeometry();
        const pos = readAccessor(attrs.POSITION);
        if (!pos) continue;
        geom.setAttribute(
          "position",
          new THREE.BufferAttribute(pos.array, pos.itemSize, pos.normalized)
        );

        if (attrs.NORMAL !== undefined) {
          const norm = readAccessor(attrs.NORMAL);
          if (norm) {
            geom.setAttribute(
              "normal",
              new THREE.BufferAttribute(norm.array, norm.itemSize, norm.normalized)
            );
          }
        }
        if (attrs.TEXCOORD_0 !== undefined) {
          const uv = readAccessor(attrs.TEXCOORD_0);
          if (uv) {
            geom.setAttribute(
              "uv",
              new THREE.BufferAttribute(uv.array, uv.itemSize, uv.normalized)
            );
          }
        }
        if (prim.indices !== undefined) {
          const idx = readAccessor(prim.indices);
          if (idx) {
            geom.setIndex(new THREE.BufferAttribute(idx.array, 1));
          }
        }
        if (!geom.attributes.normal) {
          geom.computeVertexNormals();
        }

        // Morph targets (VRM blendshapes like aa / Fcl_MTH_A / mouthOpen)
        let mouthTargetIdx = -1;
        if (Array.isArray(prim.targets) && prim.targets.length > 0) {
          const morphPositions = [];
          for (let ti = 0; ti < prim.targets.length; ti++) {
            const tgt = prim.targets[ti];
            if (tgt.POSITION !== undefined) {
              const mp = readAccessor(tgt.POSITION);
              if (mp) {
                morphPositions.push(new THREE.BufferAttribute(mp.array, mp.itemSize));
              }
            }
            const tName = (targetNames[ti] || "").toLowerCase();
            if (
              mouthTargetIdx === -1 &&
              (tName === "aa" ||
                tName === "a" ||
                tName.includes("mth_a") ||
                tName.includes("mouthopen") ||
                tName.includes("mouth_open") ||
                tName.includes("viseme_aa"))
            ) {
              mouthTargetIdx = morphPositions.length - 1;
            }
          }
          if (morphPositions.length > 0) {
            geom.morphAttributes.position = morphPositions;
            geom.morphTargetsRelative = true;
          }
        }

        const mat = getMaterial(prim.material);
        if (geom.morphAttributes.position && geom.morphAttributes.position.length > 0) {
          mat.morphTargets = true;
        }
        const mesh = new THREE.Mesh(geom, mat);
        if (geom.morphAttributes.position && geom.morphAttributes.position.length > 0) {
          mesh.updateMorphTargets();
          if (mouthTargetIdx >= 0 && mesh.morphTargetInfluences) {
            mouthMorphBindings.push({ mesh, index: mouthTargetIdx });
          }
        }
        group.add(mesh);
      }

      return group;
    }

    function buildNode(nodeIndex) {
      const def = gltfJson.nodes && gltfJson.nodes[nodeIndex];
      if (!def) return new THREE.Group();
      const obj = def.mesh !== undefined ? buildMesh(def.mesh) : new THREE.Group();
      if (def.name) obj.name = def.name;

      if (Array.isArray(def.matrix) && def.matrix.length === 16) {
        const m4 = new THREE.Matrix4().fromArray(def.matrix);
        m4.decompose(obj.position, obj.quaternion, obj.scale);
      } else {
        if (Array.isArray(def.translation)) {
          obj.position.set(def.translation[0], def.translation[1], def.translation[2]);
        }
        if (Array.isArray(def.rotation)) {
          obj.quaternion.set(def.rotation[0], def.rotation[1], def.rotation[2], def.rotation[3]);
        }
        if (Array.isArray(def.scale)) {
          obj.scale.set(def.scale[0], def.scale[1], def.scale[2]);
        }
      }

      if (Array.isArray(def.children)) {
        for (const childIdx of def.children) {
          obj.add(buildNode(childIdx));
        }
      }
      return obj;
    }

    const root = new THREE.Group();
    const sceneIdx = gltfJson.scene !== undefined ? gltfJson.scene : 0;
    const sceneDef = gltfJson.scenes && gltfJson.scenes[sceneIdx];
    if (sceneDef && Array.isArray(sceneDef.nodes)) {
      for (const nIdx of sceneDef.nodes) {
        root.add(buildNode(nIdx));
      }
    } else if (Array.isArray(gltfJson.nodes)) {
      root.add(buildNode(0));
    }

    // Auto-scale and ground the avatar to height ~1.82m standing on y=0
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.y, size.x, size.z, 0.001);
    const targetHeight = 1.82;
    const scale = targetHeight / (size.y > 0.01 ? size.y : maxDim);
    root.scale.multiplyScalar(scale);

    root.updateMatrixWorld(true);
    const scaledBox = new THREE.Box3().setFromObject(root);
    const scaledCenter = new THREE.Vector3();
    scaledBox.getCenter(scaledCenter);
    root.position.x -= scaledCenter.x;
    root.position.z -= scaledCenter.z;
    root.position.y -= scaledBox.min.y;

    // VRM 0.x faces -Z by default; rotate toward camera (+Z) if VRM 0 extension detected
    const isVrm0 = !!(gltfJson.extensions && gltfJson.extensions.VRM);
    if (isVrm0) {
      root.rotation.y += Math.PI;
    }

    return {
      group: root,
      mouthMorphBindings: mouthMorphBindings,
      cleanup: function () {
        blobUrls.forEach((u) => {
          try { URL.revokeObjectURL(u); } catch (_) {}
        });
      },
    };
  }

  /* ------------------------------------------------------------------------
     HoloScene Class
     ------------------------------------------------------------------------ */
  class HoloScene {
    constructor(canvas) {
      this.canvas = canvas;
      this.state = "IDLE";
      this.stateTime = 0;
      this.elapsed = 0;
      this.mouthAmplitude = 0;
      this.smoothMouth = 0;
      this.fpsCap = 45;
      this.frameIntervalMs = 1000 / this.fpsCap;
      this.lastRenderTime = 0;
      this.rafId = null;
      this.disposed = false;
      this.webglOk = false;

      // Avatar world targets
      this.homePos = { x: 0.28, z: 0.12, rotY: -0.06 };
      this.deskPos = { x: -1.35, z: 0.56, rotY: -1.08 };
      this.talkPos = { x: 0.12, z: 0.36, rotY: 0.0 };

      // Custom GLB/VRM state
      this.customAvatar = null;
      this.customMouthBindings = [];
      this.customCleanup = null;

      // Desk CanvasTexture terminal state
      this.deskLines = [
        "HOLODECK // NEURAL DESK READY",
        "LINK: LOCALHOST // PORT 8080",
        "STATUS: STANDBY",
      ];
      this.deskCursorBlink = 0;
      this.deskTypeTimer = 0;
      this.deskSynthIdx = 0;
      this.deskSynthChar = 0;
      this.deskDirty = true;
      this.lastCanvasUpload = 0;

      if (!THREE || !canvas) {
        console.warn("[HoloScene] Three.js or canvas missing.");
        return;
      }

      try {
        this._initRenderer();
        this._initLights();
        this._initEnvironment();
        this._initHoloDesk();
        this._initAvatarRig();
        this._initTetherBeam();
        this._bindResize();
        this.webglOk = true;
        this._startLoop();
      } catch (err) {
        console.error("[HoloScene] WebGL initialization failed:", err);
        this.webglOk = false;
      }
    }

    _initRenderer() {
      this.scene = new THREE.Scene();
      this.scene.fog = new THREE.FogExp2(0x040914, 0.058);

      const w = this.canvas.clientWidth || window.innerWidth || 1280;
      const h = this.canvas.clientHeight || window.innerHeight || 720;

      this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 60);
      this.camera.position.set(0.0, 1.78, 5.15);
      this.camera.lookAt(-0.15, 1.18, 0.0);

      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      this.renderer.setSize(w, h, false);
      this.renderer.outputEncoding = THREE.sRGBEncoding;
    }

    _initLights() {
      const hemi = new THREE.HemisphereLight(0x88eeff, 0x08162e, 0.95);
      this.scene.add(hemi);

      const key = new THREE.DirectionalLight(0x00f0ff, 1.05);
      key.position.set(3, 5, 4);
      this.scene.add(key);

      const rim = new THREE.DirectionalLight(0xffb020, 0.65);
      rim.position.set(-4, 3, -2);
      this.scene.add(rim);

      this.coreLight = new THREE.PointLight(0x00f0ff, 1.2, 6);
      this.coreLight.position.set(0.28, 1.4, 0.8);
      this.scene.add(this.coreLight);
    }

    _initEnvironment() {
      // Subtle glowing cyan perspective grid floor
      const gridMain = new THREE.GridHelper(22, 32, 0x00f0ff, 0x0a3454);
      gridMain.position.y = 0;
      gridMain.material.transparent = true;
      gridMain.material.opacity = 0.34;
      this.scene.add(gridMain);

      // Circular hologram emitter pad beneath avatar
      this.emitterGroup = new THREE.Group();
      this.emitterGroup.position.set(0.22, 0.008, 0.15);
      this.scene.add(this.emitterGroup);

      const padRingOuter = new THREE.Mesh(
        new THREE.RingGeometry(1.18, 1.26, 64),
        new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.7,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      padRingOuter.rotation.x = -Math.PI / 2;
      this.emitterGroup.add(padRingOuter);
      this.padRingOuter = padRingOuter;

      const padRingInner = new THREE.Mesh(
        new THREE.RingGeometry(0.72, 0.78, 48),
        new THREE.MeshBasicMaterial({
          color: 0xffb020,
          transparent: true,
          opacity: 0.55,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      padRingInner.rotation.x = -Math.PI / 2;
      this.emitterGroup.add(padRingInner);
      this.padRingInner = padRingInner;

      const padGlow = new THREE.Mesh(
        new THREE.CircleGeometry(1.22, 48),
        new THREE.MeshBasicMaterial({
          map: createGlowTexture("rgba(0,240,255,0.45)", "rgba(0,180,255,0.12)"),
          transparent: true,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      padGlow.rotation.x = -Math.PI / 2;
      this.emitterGroup.add(padGlow);

      // Ambient floating hologram data dust (lightweight: 140 points)
      const count = 140;
      const positions = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        positions[i * 3] = (Math.random() - 0.5) * 10;
        positions[i * 3 + 1] = Math.random() * 3.8 + 0.15;
        positions[i * 3 + 2] = (Math.random() - 0.5) * 7;
      }
      const pGeom = new THREE.BufferGeometry();
      pGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const pMat = new THREE.PointsMaterial({
        color: 0x00f0ff,
        size: 0.035,
        transparent: true,
        opacity: 0.55,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.dustPoints = new THREE.Points(pGeom, pMat);
      this.scene.add(this.dustPoints);
    }

    _initHoloDesk() {
      // Left-side floating holographic desk & angled terminal screen
      this.deskGroup = new THREE.Group();
      this.deskGroup.position.set(-2.05, 0.0, 0.28);
      this.deskGroup.rotation.y = 0.42;
      this.scene.add(this.deskGroup);

      // Floating tabletop
      const topGeom = new THREE.BoxGeometry(1.55, 0.05, 0.78);
      const topMat = new THREE.MeshBasicMaterial({
        color: 0x00c8ff,
        transparent: true,
        opacity: 0.14,
      });
      const tabletop = new THREE.Mesh(topGeom, topMat);
      tabletop.position.set(0, 0.96, 0);
      this.deskGroup.add(tabletop);

      const topEdges = new THREE.LineSegments(
        new THREE.EdgesGeometry(topGeom),
        new THREE.LineBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.85,
        })
      );
      tabletop.add(topEdges);

      // Emitter support ring under desk
      const deskBaseRing = new THREE.Mesh(
        new THREE.RingGeometry(0.45, 0.52, 36),
        new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.45,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      deskBaseRing.rotation.x = -Math.PI / 2;
      deskBaseRing.position.y = 0.015;
      this.deskGroup.add(deskBaseRing);

      // Floating holographic keyboard strip
      const kbGeom = new THREE.BoxGeometry(0.76, 0.018, 0.26);
      this.kbMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.28,
        blending: THREE.AdditiveBlending,
      });
      this.holoKeyboard = new THREE.Mesh(kbGeom, this.kbMat);
      this.holoKeyboard.position.set(0, 1.0, 0.16);
      this.deskGroup.add(this.holoKeyboard);

      const kbEdges = new THREE.LineSegments(
        new THREE.EdgesGeometry(kbGeom),
        new THREE.LineBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.78 })
      );
      this.holoKeyboard.add(kbEdges);

      // Dynamic CanvasTexture angled terminal screen
      this.deskCanvas = document.createElement("canvas");
      this.deskCanvas.width = 512;
      this.deskCanvas.height = 320;
      this.deskCtx = this.deskCanvas.getContext("2d");
      this.deskTexture = new THREE.CanvasTexture(this.deskCanvas);
      this.deskTexture.minFilter = THREE.LinearFilter;

      const screenGeom = new THREE.PlaneGeometry(1.48, 0.92);
      const screenMat = new THREE.MeshBasicMaterial({
        map: this.deskTexture,
        transparent: true,
        opacity: 0.92,
        side: THREE.DoubleSide,
      });
      this.deskScreen = new THREE.Mesh(screenGeom, screenMat);
      this.deskScreen.position.set(0, 1.56, -0.22);
      this.deskScreen.rotation.x = -0.14;
      this.deskGroup.add(this.deskScreen);

      const screenBorder = new THREE.LineSegments(
        new THREE.EdgesGeometry(screenGeom),
        new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.95 })
      );
      this.deskScreen.add(screenBorder);

      this._redrawDeskCanvas();
    }

    _redrawDeskCanvas() {
      if (!this.deskCtx) return;
      const ctx = this.deskCtx;
      const w = this.deskCanvas.width;
      const h = this.deskCanvas.height;

      // Deep navy translucent glass
      ctx.fillStyle = "rgba(4, 14, 30, 0.92)";
      ctx.fillRect(0, 0, w, h);

      // Scanlines
      ctx.fillStyle = "rgba(0, 240, 255, 0.045)";
      for (let y = 0; y < h; y += 6) {
        ctx.fillRect(0, y, w, 2);
      }

      // Header bar
      ctx.fillStyle = "rgba(0, 240, 255, 0.18)";
      ctx.fillRect(0, 0, w, 34);
      ctx.fillStyle = "#00f0ff";
      ctx.font = "bold 15px monospace";
      ctx.fillText("HOLODECK // TERMINAL MATRIX", 14, 22);

      const isTyping = this.state === "TYPING";
      ctx.fillStyle = isTyping ? "#ffb020" : "#22f59e";
      ctx.fillText(isTyping ? "[TYPING]" : "[" + this.state + "]", w - 120, 22);

      // Code/Log Lines
      ctx.font = "14px monospace";
      const visible = this.deskLines.slice(-11);
      let y = 58;
      for (let i = 0; i < visible.length; i++) {
        const line = visible[i];
        if (line.startsWith("$") || line.startsWith(">")) {
          ctx.fillStyle = "#ffb020";
        } else if (line.includes("[ERR]") || line.includes("FAIL")) {
          ctx.fillStyle = "#ff5577";
        } else {
          ctx.fillStyle = "#7cf7ff";
        }
        ctx.fillText(line.slice(0, 52), 14, y);
        y += 22;
      }

      // Blinking cursor
      if (Math.floor(this.elapsed * 3) % 2 === 0) {
        ctx.fillStyle = isTyping ? "#ffb020" : "#00f0ff";
        ctx.fillRect(14, Math.min(y, h - 18), 10, 14);
      }

      this.deskTexture.needsUpdate = true;
      this.deskDirty = false;
    }

    pushDeskLine(text) {
      if (!text) return;
      const clean = String(text).replace(/\r/g, "").trim();
      if (!clean) return;
      this.deskLines.push(clean);
      if (this.deskLines.length > 40) {
        this.deskLines.splice(0, this.deskLines.length - 40);
      }
      this.deskDirty = true;
    }

    _makeHoloPart(geom, opts) {
      const o = opts || {};
      const group = new THREE.Group();
      const fillMat = new THREE.MeshBasicMaterial({
        color: o.color !== undefined ? o.color : 0x00d8ff,
        transparent: true,
        opacity: o.opacity !== undefined ? o.opacity : 0.16,
        wireframe: !!o.wireframe,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geom, fillMat);
      group.add(mesh);

      const edgeMat = new THREE.LineBasicMaterial({
        color: o.edgeColor !== undefined ? o.edgeColor : 0x00f0ff,
        transparent: true,
        opacity: o.edgeOpacity !== undefined ? o.edgeOpacity : 0.85,
      });
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geom), edgeMat);
      group.add(edges);

      return { group, mesh, edges, fillMat, edgeMat };
    }

    _initAvatarRig() {
      // Master avatar container (moves across stage)
      this.avatarRoot = new THREE.Group();
      this.avatarRoot.position.set(this.homePos.x, 0, this.homePos.z);
      this.avatarRoot.rotation.y = this.homePos.rotY;
      this.scene.add(this.avatarRoot);

      // Procedural wireframe rig container (hidden when custom GLB/VRM is loaded)
      this.proceduralRig = new THREE.Group();
      this.avatarRoot.add(this.proceduralRig);

      // Custom GLB/VRM container
      this.customRigHolder = new THREE.Group();
      this.avatarRoot.add(this.customRigHolder);

      // Hips / pelvis pivot (y = 0.96)
      this.hips = new THREE.Group();
      this.hips.position.set(0, 0.96, 0);
      this.proceduralRig.add(this.hips);

      const pelvis = this._makeHoloPart(new THREE.CylinderGeometry(0.16, 0.13, 0.16, 8), {
        opacity: 0.2,
      });
      this.hips.add(pelvis.group);

      // Torso pivot
      this.torso = new THREE.Group();
      this.torso.position.set(0, 0.08, 0);
      this.hips.add(this.torso);

      const chest = this._makeHoloPart(new THREE.CylinderGeometry(0.23, 0.15, 0.48, 8), {
        opacity: 0.18,
      });
      chest.group.position.y = 0.25;
      this.torso.add(chest.group);

      // Glowing Stark-style chest reactor core
      const coreRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.075, 0.014, 8, 24),
        new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          blending: THREE.AdditiveBlending,
        })
      );
      coreRing.position.set(0, 0.31, 0.19);
      this.torso.add(coreRing);
      this.coreRing = coreRing;

      const coreSprite = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: createGlowTexture("rgba(180,252,255,0.95)", "rgba(0,240,255,0.38)"),
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      coreSprite.scale.set(0.32, 0.32, 1);
      coreSprite.position.set(0, 0.31, 0.21);
      this.torso.add(coreSprite);
      this.coreSprite = coreSprite;

      // Neck & Head Group
      this.headGroup = new THREE.Group();
      this.headGroup.position.set(0, 0.56, 0);
      this.torso.add(this.headGroup);

      const neck = this._makeHoloPart(new THREE.CylinderGeometry(0.06, 0.075, 0.1, 8), {
        opacity: 0.2,
      });
      neck.group.position.y = 0.03;
      this.headGroup.add(neck.group);

      // Upper cranium
      const cranium = this._makeHoloPart(new THREE.IcosahedronGeometry(0.165, 1), {
        opacity: 0.16,
      });
      cranium.group.position.set(0, 0.21, 0);
      cranium.group.scale.set(0.92, 1.02, 0.96);
      this.headGroup.add(cranium.group);

      // Glowing HUD Visor across eyes
      this.visorMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.92,
        blending: THREE.AdditiveBlending,
      });
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.048, 0.06), this.visorMat);
      visor.position.set(0, 0.23, 0.135);
      this.headGroup.add(visor);

      // Articulated Jaw / Mouth Pivot
      this.jawPivot = new THREE.Group();
      this.jawPivot.position.set(0, 0.13, 0.04);
      this.headGroup.add(this.jawPivot);

      const jawMesh = this._makeHoloPart(new THREE.BoxGeometry(0.14, 0.055, 0.14), {
        color: 0x00f0ff,
        edgeColor: 0x66f8ff,
        opacity: 0.22,
      });
      jawMesh.group.position.set(0, -0.025, 0.06);
      this.jawPivot.add(jawMesh.group);

      // Glowing mouth vocal bar & ring driven directly by mouthAmplitude
      this.mouthGlowMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.5,
        blending: THREE.AdditiveBlending,
      });
      this.mouthBar = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.018, 0.02), this.mouthGlowMat);
      this.mouthBar.position.set(0, 0.125, 0.155);
      this.headGroup.add(this.mouthBar);

      this.vocalRingMat = new THREE.MeshBasicMaterial({
        color: 0x22f59e,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.vocalRing = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.215, 36), this.vocalRingMat);
      this.vocalRing.position.set(0, 0.17, 0.18);
      this.headGroup.add(this.vocalRing);

      // Concentric Thinking HUD Rings around head
      this.thinkingRings = new THREE.Group();
      this.thinkingRings.position.set(0, 0.22, 0);
      this.headGroup.add(this.thinkingRings);

      this.thinkRing1Mat = new THREE.MeshBasicMaterial({
        color: 0xffb020,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.thinkRing1 = new THREE.Mesh(
        new THREE.TorusGeometry(0.32, 0.008, 8, 42),
        this.thinkRing1Mat
      );
      this.thinkRing1.rotation.x = Math.PI / 2.6;
      this.thinkingRings.add(this.thinkRing1);

      this.thinkRing2Mat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.thinkRing2 = new THREE.Mesh(
        new THREE.TorusGeometry(0.4, 0.006, 8, 48),
        this.thinkRing2Mat
      );
      this.thinkRing2.rotation.x = -Math.PI / 3;
      this.thinkRing2.rotation.y = 0.5;
      this.thinkingRings.add(this.thinkRing2);

      // Arms (Left & Right with Shoulder -> UpperArm -> Elbow -> Forearm -> Hand)
      const buildArm = (side) => {
        const sign = side === "left" ? -1 : 1;
        const shoulder = new THREE.Group();
        shoulder.position.set(sign * 0.28, 0.45, 0);
        this.torso.add(shoulder);

        const shoulderJoint = this._makeHoloPart(new THREE.OctahedronGeometry(0.055, 0), {
          edgeColor: 0xffb020,
          opacity: 0.24,
        });
        shoulder.add(shoulderJoint.group);

        const upperArm = this._makeHoloPart(new THREE.CylinderGeometry(0.048, 0.04, 0.3, 8), {
          opacity: 0.16,
        });
        upperArm.group.position.y = -0.15;
        shoulder.add(upperArm.group);

        const elbow = new THREE.Group();
        elbow.position.set(0, -0.31, 0);
        shoulder.add(elbow);

        const elbowJoint = this._makeHoloPart(new THREE.OctahedronGeometry(0.042, 0), {
          opacity: 0.2,
        });
        elbow.add(elbowJoint.group);

        const forearm = this._makeHoloPart(new THREE.CylinderGeometry(0.04, 0.032, 0.28, 8), {
          opacity: 0.18,
        });
        forearm.group.position.y = -0.14;
        elbow.add(forearm.group);

        const hand = this._makeHoloPart(new THREE.BoxGeometry(0.06, 0.09, 0.035), {
          edgeColor: 0x66f8ff,
          opacity: 0.26,
        });
        hand.group.position.set(0, -0.31, 0.01);
        elbow.add(hand.group);

        return { shoulder, elbow, hand: hand.group };
      };

      this.leftArm = buildArm("left");
      this.rightArm = buildArm("right");

      // Legs (Left & Right with Hip -> Thigh -> Knee -> Shin -> Foot)
      const buildLeg = (side) => {
        const sign = side === "left" ? -1 : 1;
        const hip = new THREE.Group();
        hip.position.set(sign * 0.11, -0.04, 0);
        this.hips.add(hip);

        const thigh = this._makeHoloPart(new THREE.CylinderGeometry(0.068, 0.052, 0.44, 8), {
          opacity: 0.16,
        });
        thigh.group.position.y = -0.22;
        hip.add(thigh.group);

        const knee = new THREE.Group();
        knee.position.set(0, -0.45, 0);
        hip.add(knee);

        const shin = this._makeHoloPart(new THREE.CylinderGeometry(0.05, 0.038, 0.42, 8), {
          opacity: 0.16,
        });
        shin.group.position.y = -0.21;
        knee.add(shin.group);

        const foot = this._makeHoloPart(new THREE.BoxGeometry(0.085, 0.045, 0.18), {
          edgeColor: 0x00f0ff,
          opacity: 0.22,
        });
        foot.group.position.set(0, -0.43, 0.045);
        knee.add(foot.group);

        return { hip, knee };
      };

      this.leftLeg = buildLeg("left");
      this.rightLeg = buildLeg("right");

      // Listening Mic Halo Rings around Avatar
      this.listeningRings = [];
      for (let i = 0; i < 3; i++) {
        const mat = new THREE.MeshBasicMaterial({
          color: i % 2 === 0 ? 0xffb020 : 0x00f0ff,
          transparent: true,
          opacity: 0.0,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const ring = new THREE.Mesh(new THREE.RingGeometry(0.52, 0.56, 48), mat);
        ring.rotation.x = -Math.PI / 2;
        ring.position.y = 0.25 + i * 0.48;
        this.avatarRoot.add(ring);
        this.listeningRings.push({ mesh: ring, mat: mat, phase: i * 0.33 });
      }
    }

    _initTetherBeam() {
      // Glowing holographic tether beam swept during DRAG_PANEL
      const pts = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 1, 1)];
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      this.tetherMat = new THREE.LineBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
      });
      this.tetherLine = new THREE.Line(geom, this.tetherMat);
      this.scene.add(this.tetherLine);

      this.tetherOrbMat = new THREE.MeshBasicMaterial({
        color: 0xffb020,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.tetherOrb = new THREE.Mesh(new THREE.TorusGeometry(0.18, 0.016, 8, 32), this.tetherOrbMat);
      this.scene.add(this.tetherOrb);
    }

    _bindResize() {
      this._onResize = () => {
        if (!this.renderer || !this.camera) return;
        const w = this.canvas.clientWidth || window.innerWidth || 1280;
        const h = this.canvas.clientHeight || window.innerHeight || 720;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h, false);
      };
      window.addEventListener("resize", this._onResize);
    }

    setState(newState) {
      const normalized = String(newState || "IDLE").toUpperCase();
      const valid = VALID_STATES.includes(normalized) ? normalized : "IDLE";
      if (this.state !== valid) {
        this.state = valid;
        this.stateTime = 0;
        this.deskDirty = true;
      }
    }

    setMouthAmplitude(amp) {
      this.mouthAmplitude = clamp(Number(amp) || 0, 0, 1);
    }

    setFpsCap(fps) {
      const capped = clamp(Number(fps) || 45, 24, 60);
      this.fpsCap = capped;
      this.frameIntervalMs = 1000 / capped;
    }

    async loadAvatarFile(file) {
      if (!file) throw new Error("No avatar file selected.");
      const name = (file.name || "").toLowerCase();
      if (!name.endsWith(".glb") && !name.endsWith(".vrm")) {
        throw new Error("Please choose a .glb or .vrm file.");
      }
      const buffer = await file.arrayBuffer();
      const parsed = parseGLBArrayBuffer(buffer);

      this.resetAvatar();
      this.customAvatar = parsed.group;
      this.customMouthBindings = parsed.mouthMorphBindings || [];
      this.customCleanup = parsed.cleanup;
      this.customRigHolder.add(this.customAvatar);
      this.proceduralRig.visible = false;
      this.pushDeskLine("> AVATAR LOADED: " + file.name);
      return {
        fileName: file.name,
        hasMorphLipSync: this.customMouthBindings.length > 0,
      };
    }

    resetAvatar() {
      if (this.customAvatar) {
        this.customRigHolder.remove(this.customAvatar);
        this.customAvatar.traverse((obj) => {
          if (obj.geometry) obj.geometry.dispose();
          if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            mats.forEach((m) => {
              if (m.map) m.map.dispose();
              m.dispose();
            });
          }
        });
        this.customAvatar = null;
      }
      if (this.customCleanup) {
        this.customCleanup();
        this.customCleanup = null;
      }
      this.customMouthBindings = [];
      this.proceduralRig.visible = true;
    }

    _startLoop() {
      const tick = (now) => {
        if (this.disposed) return;
        this.rafId = requestAnimationFrame(tick);
        if (document.hidden) return;

        const deltaMs = now - this.lastRenderTime;
        if (deltaMs < this.frameIntervalMs - 1) return;
        this.lastRenderTime = now;

        const dt = Math.min(deltaMs / 1000, 0.08);
        this._update(dt, now);
        this.renderer.render(this.scene, this.camera);
      };
      this.rafId = requestAnimationFrame(tick);
    }

    _update(dt, now) {
      this.elapsed += dt;
      this.stateTime += dt;
      this.smoothMouth = damp(this.smoothMouth, this.mouthAmplitude, 22, dt);

      const t = this.elapsed;
      const st = this.state;

      // Ambient rotations
      if (this.padRingOuter) this.padRingOuter.rotation.z = t * 0.25;
      if (this.padRingInner) this.padRingInner.rotation.z = -t * 0.42;
      if (this.dustPoints) this.dustPoints.rotation.y = t * 0.03;

      // Desk terminal live typing while TYPING
      if (st === "TYPING") {
        this.deskTypeTimer += dt;
        if (this.deskTypeTimer > 0.065) {
          this.deskTypeTimer = 0;
          const fullLine = SYNTHETIC_CODE_LINES[this.deskSynthIdx % SYNTHETIC_CODE_LINES.length];
          this.deskSynthChar += 3;
          if (this.deskSynthChar >= fullLine.length) {
            this.pushDeskLine(fullLine);
            this.deskSynthIdx++;
            this.deskSynthChar = 0;
          } else {
            const partial = fullLine.slice(0, this.deskSynthChar);
            if (this.deskLines.length && this.deskLines[this.deskLines.length - 1].startsWith("» ")) {
              this.deskLines[this.deskLines.length - 1] = "» " + partial;
            } else {
              this.deskLines.push("» " + partial);
            }
            this.deskDirty = true;
          }
        }
        this.kbMat.opacity = 0.35 + Math.sin(t * 24) * 0.16;
      } else {
        this.kbMat.opacity = damp(this.kbMat.opacity, 0.22, 6, dt);
      }

      // Throttled desk canvas redraw (~12 Hz max)
      if ((this.deskDirty || Math.floor(t * 2) !== this.deskCursorBlink) && now - this.lastCanvasUpload > 80) {
        this.deskCursorBlink = Math.floor(t * 2);
        this.lastCanvasUpload = now;
        this._redrawDeskCanvas();
      }

      // Stage locomotion targets per state
      let targetX = this.homePos.x;
      let targetZ = this.homePos.z;
      let targetRotY = this.homePos.rotY;

      if (st === "WALK_TO_DESK" || st === "TYPING") {
        targetX = this.deskPos.x;
        targetZ = this.deskPos.z;
        targetRotY = this.deskPos.rotY;
      } else if (st === "DRAG_PANEL") {
        targetX = -0.82;
        targetZ = 0.45;
        targetRotY = 0.22;
      } else if (st === "TALKING") {
        targetX = this.talkPos.x;
        targetZ = this.talkPos.z;
        targetRotY = this.talkPos.rotY;
      }

      const prevX = this.avatarRoot.position.x;
      const prevZ = this.avatarRoot.position.z;
      const moveSpeed = st === "WALK_TO_DESK" ? 3.8 : 2.8;
      this.avatarRoot.position.x = damp(this.avatarRoot.position.x, targetX, moveSpeed, dt);
      this.avatarRoot.position.z = damp(this.avatarRoot.position.z, targetZ, moveSpeed, dt);
      this.avatarRoot.rotation.y = damp(this.avatarRoot.rotation.y, targetRotY, 4.5, dt);

      const moveDist = Math.hypot(
        this.avatarRoot.position.x - prevX,
        this.avatarRoot.position.z - prevZ
      );
      const isWalking = st === "WALK_TO_DESK" || moveDist / Math.max(dt, 0.001) > 0.18;

      // Update core light position
      this.coreLight.position.set(
        this.avatarRoot.position.x,
        1.45,
        this.avatarRoot.position.z + 0.55
      );

      // Desired joint poses
      let hipsY = 0.96 + Math.sin(t * 2.2) * 0.024;
      let torsoPitch = 0;
      let torsoYaw = 0;
      let headPitch = Math.sin(t * 1.1) * 0.03;
      let headYaw = Math.sin(t * 0.7) * 0.08;
      let headRoll = 0;

      let lShX = 0.06, lShZ = 0.14, lElbX = -0.22;
      let rShX = 0.06, rShZ = -0.14, rElbX = -0.22;
      let lHipX = 0, lKneeX = 0;
      let rHipX = 0, rKneeX = 0;

      let thinkAlpha = 0;
      let listenAlpha = 0;
      let tetherAlpha = 0;
      let visorHex = 0x00f0ff;

      if (st === "IDLE") {
        lShX = Math.sin(t * 1.6) * 0.06;
        rShX = -Math.sin(t * 1.6) * 0.06;
      } else if (st === "LISTENING") {
        torsoPitch = 0.12;
        headPitch = -0.05;
        headRoll = 0.08;
        lShX = -0.18;
        rShX = -0.18;
        lElbX = -0.55;
        rElbX = -0.55;
        listenAlpha = 1;
        visorHex = 0xffb020;
      } else if (st === "THINKING") {
        headRoll = -0.16;
        headPitch = -0.06 + Math.sin(t * 2.4) * 0.04;
        headYaw = Math.sin(t * 1.4) * 0.18;
        rShX = -0.82;
        rShZ = 0.16;
        rElbX = -1.32;
        thinkAlpha = 1;
        visorHex = 0xffb020;
      } else if (st === "TYPING") {
        torsoPitch = 0.18;
        headPitch = 0.12;
        headYaw = Math.sin(t * 4.5) * 0.06;
        lShX = -0.78 + Math.sin(t * 18) * 0.08;
        rShX = -0.78 + Math.cos(t * 19.5) * 0.08;
        lShZ = 0.08;
        rShZ = -0.08;
        lElbX = -0.95 + Math.cos(t * 22) * 0.18;
        rElbX = -0.95 + Math.sin(t * 24) * 0.18;
        visorHex = 0xffb020;
      } else if (st === "DRAG_PANEL") {
        const sweep = clamp(this.stateTime / 0.85, 0, 1);
        torsoYaw = lerp(-0.35, 0.35, sweep);
        rShX = -1.25;
        rShZ = lerp(-0.65, 0.28, sweep);
        rElbX = -0.25;
        lShX = -0.35;
        lElbX = -0.7;
        tetherAlpha = 1;
        visorHex = 0x00f0ff;
      } else if (st === "TALKING") {
        const amp = this.smoothMouth;
        torsoPitch = 0.04;
        headPitch = -0.02 + Math.sin(t * 4.2) * 0.04 * (0.3 + amp);
        headYaw = Math.sin(t * 1.8) * 0.1;
        lShX = -0.28 - amp * 0.22;
        rShX = -0.32 - Math.sin(t * 5) * 0.14 * (0.3 + amp);
        lElbX = -0.75 - amp * 0.25;
        rElbX = -0.8 - amp * 0.3;
        visorHex = 0x22f59e;
      }

      // Walk stride overlay when moving across stage
      if (isWalking) {
        const stride = t * 8.5;
        hipsY = 0.96 + Math.abs(Math.sin(stride)) * 0.055;
        lHipX = Math.sin(stride) * 0.52;
        rHipX = -Math.sin(stride) * 0.52;
        lKneeX = Math.max(0, -Math.cos(stride)) * 0.65;
        rKneeX = Math.max(0, Math.cos(stride)) * 0.65;
        if (st === "WALK_TO_DESK") {
          lShX = -Math.sin(stride) * 0.45;
          rShX = Math.sin(stride) * 0.45;
          lElbX = -0.35;
          rElbX = -0.35;
        }
      }

      // Apply smoothly damped transforms to procedural rig
      this.hips.position.y = damp(this.hips.position.y, hipsY, 10, dt);
      this.torso.rotation.x = damp(this.torso.rotation.x, torsoPitch, 8, dt);
      this.torso.rotation.y = damp(this.torso.rotation.y, torsoYaw, 8, dt);

      this.headGroup.rotation.x = damp(this.headGroup.rotation.x, headPitch, 9, dt);
      this.headGroup.rotation.y = damp(this.headGroup.rotation.y, headYaw, 9, dt);
      this.headGroup.rotation.z = damp(this.headGroup.rotation.z, headRoll, 9, dt);

      this.leftArm.shoulder.rotation.x = damp(this.leftArm.shoulder.rotation.x, lShX, 12, dt);
      this.leftArm.shoulder.rotation.z = damp(this.leftArm.shoulder.rotation.z, lShZ, 12, dt);
      this.leftArm.elbow.rotation.x = damp(this.leftArm.elbow.rotation.x, lElbX, 12, dt);

      this.rightArm.shoulder.rotation.x = damp(this.rightArm.shoulder.rotation.x, rShX, 12, dt);
      this.rightArm.shoulder.rotation.z = damp(this.rightArm.shoulder.rotation.z, rShZ, 12, dt);
      this.rightArm.elbow.rotation.x = damp(this.rightArm.elbow.rotation.x, rElbX, 12, dt);

      this.leftLeg.hip.rotation.x = damp(this.leftLeg.hip.rotation.x, lHipX, 12, dt);
      this.leftLeg.knee.rotation.x = damp(this.leftLeg.knee.rotation.x, lKneeX, 12, dt);
      this.rightLeg.hip.rotation.x = damp(this.rightLeg.hip.rotation.x, rHipX, 12, dt);
      this.rightLeg.knee.rotation.x = damp(this.rightLeg.knee.rotation.x, rKneeX, 12, dt);

      // Visor color
      this.visorMat.color.lerp(new THREE.Color(visorHex), 1 - Math.exp(-8 * dt));

      // Articulated Jaw & Vocal Glow Ring (real-time amplitude!)
      const activeMouth = st === "TALKING" ? Math.max(this.smoothMouth, 0.05) : this.smoothMouth;
      this.jawPivot.rotation.x = activeMouth * 0.42;
      this.mouthBar.scale.y = 1 + activeMouth * 3.2;
      this.mouthGlowMat.opacity = 0.35 + activeMouth * 0.65;
      this.vocalRingMat.opacity = damp(
        this.vocalRingMat.opacity,
        st === "TALKING" ? 0.25 + activeMouth * 0.72 : 0.0,
        14,
        dt
      );
      const vrScale = 0.85 + activeMouth * 0.55;
      this.vocalRing.scale.set(vrScale, vrScale, 1);

      // Drive custom GLB/VRM subtle hover & morph-target lip-sync if loaded
      if (this.customAvatar) {
        this.customRigHolder.position.y = Math.sin(t * 2.2) * 0.025 + (isWalking ? Math.abs(Math.sin(t * 8.5)) * 0.05 : 0);
        this.customRigHolder.rotation.x = damp(this.customRigHolder.rotation.x, torsoPitch * 0.5, 8, dt);
        for (const binding of this.customMouthBindings) {
          binding.mesh.morphTargetInfluences[binding.index] = activeMouth;
        }
      }

      // Thinking HUD rings
      this.thinkRing1Mat.opacity = damp(this.thinkRing1Mat.opacity, thinkAlpha * 0.85, 8, dt);
      this.thinkRing2Mat.opacity = damp(this.thinkRing2Mat.opacity, thinkAlpha * 0.7, 8, dt);
      if (this.thinkRing1Mat.opacity > 0.01) {
        this.thinkRing1.rotation.z = t * 2.4;
        this.thinkRing2.rotation.z = -t * 1.8;
      }

      // Listening pulsing mic halo rings
      for (const r of this.listeningRings) {
        const cycle = (t * 0.85 + r.phase) % 1;
        const sc = 0.8 + cycle * 0.9;
        r.mesh.scale.set(sc, sc, 1);
        r.mat.opacity = damp(
          r.mat.opacity,
          listenAlpha > 0.5 ? (1 - cycle) * 0.75 : 0,
          10,
          dt
        );
      }

      // DRAG_PANEL Holographic Tether Beam
      this.tetherMat.opacity = damp(this.tetherMat.opacity, tetherAlpha * 0.9, 10, dt);
      this.tetherOrbMat.opacity = damp(this.tetherOrbMat.opacity, tetherAlpha * 0.85, 10, dt);
      if (this.tetherMat.opacity > 0.02) {
        const handWorld = new THREE.Vector3();
        this.rightArm.hand.getWorldPosition(handWorld);
        const sweep = clamp(this.stateTime / 0.85, 0, 1);
        const targetPt = new THREE.Vector3(
          lerp(-1.2, 0.35, sweep),
          lerp(1.45, 1.58, sweep),
          lerp(0.35, 1.05, sweep)
        );
        const posAttr = this.tetherLine.geometry.attributes.position;
        posAttr.setXYZ(0, handWorld.x, handWorld.y, handWorld.z);
        posAttr.setXYZ(1, targetPt.x, targetPt.y, targetPt.z);
        posAttr.needsUpdate = true;

        this.tetherOrb.position.copy(targetPt);
        this.tetherOrb.rotation.z = t * 4.5;
        this.tetherOrb.rotation.y = t * 2.2;
      }
    }

    dispose() {
      this.disposed = true;
      if (this.rafId) cancelAnimationFrame(this.rafId);
      if (this._onResize) window.removeEventListener("resize", this._onResize);
      this.resetAvatar();
      if (this.renderer) this.renderer.dispose();
    }
  }

  global.HoloScene = HoloScene;
})(window);
