import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import type { Tracked } from './tracker';

type Props = {
  enabled: boolean;
  objects: Tracked[];
  width: number;
  height: number;
  color: string;
  opacity: number;
  mode: string;
  placements: Array<{ x: number; y: number; kind: string }>;
};

export default function ThreeOverlay({
  enabled, objects, width, height, color, opacity, mode, placements
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const groupRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.OrthographicCamera | null>(null);

  useEffect(() => {
    if (!host.current) return;

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    camera.position.z = 5;

    const renderer = new THREE.WebGLRenderer({
      alpha: true,
      antialias: false,
      powerPreference: 'low-power',
      depth: false,
      stencil: false
    });

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    renderer.setSize(host.current.clientWidth, host.current.clientHeight);
    renderer.setClearColor(0x000000, 0);

    host.current.appendChild(renderer.domElement);

    const group = new THREE.Group();
    scene.add(group);

    rendererRef.current = renderer;
    groupRef.current = group;
    cameraRef.current = camera;

    const resize = () => {
      if (!host.current) return;
      renderer.setSize(host.current.clientWidth, host.current.clientHeight);
      renderer.render(scene, camera);
    };

    const observer = new ResizeObserver(resize);
    observer.observe(host.current);

    renderer.render(scene, camera);

    return () => {
      observer.disconnect();

      group.traverse((object) => {
        const mesh = object as THREE.Mesh;
        mesh.geometry?.dispose();

        const materials = Array.isArray(mesh.material)
          ? mesh.material
          : mesh.material ? [mesh.material] : [];

        materials.forEach((material) => material.dispose());
      });

      renderer.dispose();
      renderer.domElement.remove();

      rendererRef.current = null;
      groupRef.current = null;
      cameraRef.current = null;
    };
  }, []);

  useEffect(() => {
    const group = groupRef.current;
    const renderer = rendererRef.current;
    const camera = cameraRef.current;

    if (!group || !renderer || !camera) return;

    // Освобождаем старые ресурсы.
    while (group.children.length) {
      const object = group.children[group.children.length - 1];
      group.remove(object);

      const mesh = object as THREE.Mesh;
      mesh.geometry?.dispose();

      const materials = Array.isArray(mesh.material)
        ? mesh.material
        : mesh.material ? [mesh.material] : [];

      materials.forEach((material) => material.dispose());
    }

    // Все рамки объектов объединяются в один набор линий.
    if (enabled && mode === '3D' && width > 0 && height > 0 && objects.length) {
      const sx = 2 / width;
      const sy = 2 / height;
      const points: THREE.Vector3[] = [];

      const edges = [
        [0, 1], [1, 3], [3, 2], [2, 0],
        [4, 5], [5, 7], [7, 6], [6, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
      ];

      objects.forEach((object) => {
        const [x, y, w, h] = object.bbox;

        const left = x * sx - 1;
        const right = (x + w) * sx - 1;
        const top = 1 - y * sy;
        const bottom = 1 - (y + h) * sy;
        const depth = Math.min(w, h) * sx * 0.21;

        const vertices = [
          new THREE.Vector3(left, top, -depth),
          new THREE.Vector3(right, top, -depth),
          new THREE.Vector3(left, bottom, -depth),
          new THREE.Vector3(right, bottom, -depth),
          new THREE.Vector3(left, top, depth),
          new THREE.Vector3(right, top, depth),
          new THREE.Vector3(left, bottom, depth),
          new THREE.Vector3(right, bottom, depth)
        ];

        edges.forEach(([a, b]) => {
          points.push(vertices[a], vertices[b]);
        });
      });

      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const material = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity
      });

      group.add(new THREE.LineSegments(geometry, material));
    }

    // AR-размещения остаются отдельными объектами.
    placements.forEach((placement) => {
      const material = new THREE.MeshBasicMaterial({
        color: placement.kind === 'sphere'
          ? '#65d9ff'
          : placement.kind === 'cube' ? color : '#c6a4ff',
        wireframe: true,
        transparent: true,
        opacity: 0.9
      });

      const geometry = placement.kind === 'sphere'
        ? new THREE.SphereGeometry(0.055, 10, 8)
        : placement.kind === 'cube'
          ? new THREE.BoxGeometry(0.11, 0.11, 0.11)
          : new THREE.TorusGeometry(0.065, 0.012, 6, 16);

      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(placement.x * 2 - 1, 1 - placement.y * 2, 1);
      group.add(mesh);
    });

    renderer.render(group.parent!, camera);
  }, [enabled, objects, width, height, color, opacity, mode, placements]);

  return <div className="three-layer" ref={host} aria-hidden="true" />;
}
