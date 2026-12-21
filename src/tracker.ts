import type { DetectedObject } from '@tensorflow-models/coco-ssd';

export type ObjectCategory = 'vehicle' | 'person' | 'other';

export type Tracked = {
  id: number;
  class: string;
  category: ObjectCategory;
  score: number;
  bbox: [number, number, number, number];
  trail: Array<{ x: number; y: number }>;
};

type TrackState = Tracked & {
  vx: number;
  vy: number;
  updatedAt: number;
  missed: number;
};

const VEHICLES = new Set([
  'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'train',
]);

export const getCategory = (name: string): ObjectCategory => {
  if (name === 'person') return 'person';
  if (VEHICLES.has(name)) return 'vehicle';
  return 'other';
};

const center = (b: number[]) => ({
  x: b[0] + b[2] / 2,
  y: b[1] + b[3] / 2,
});

const shiftBox = (box: number[], vx: number, vy: number, dt: number) =>
  [
    box[0] + vx * dt,
    box[1] + vy * dt,
    box[2],
    box[3],
  ] as [number, number, number, number];

const iou = (a: number[], b: number[]) => {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-6);
};

export class ObjectTracker {
  private nextId = 1;
  private previous: TrackState[] = [];

  update(predictions: DetectedObject[]): Tracked[] {
    const now = performance.now();
    const used = new Set<number>();

    const current: TrackState[] = predictions.map((p) => {
      const box = p.bbox as [number, number, number, number];
      const category = getCategory(p.class);

      let best = -1;
      let bestScore = 0;

      this.previous.forEach((old, i) => {
        if (used.has(i) || old.class !== p.class) return;

        const dt = Math.min(now - old.updatedAt, 350);
        const predicted = shiftBox(old.bbox, old.vx, old.vy, dt);
        const overlap = iou(predicted, box);
        const a = center(predicted);
        const b = center(box);
        const distance = Math.hypot(a.x - b.x, a.y - b.y);
        const scale = Math.max(55, Math.hypot(box[2], box[3]) * 0.9);

        const proximity = Math.max(0, 1 - distance / scale);
        const score = overlap * 0.7 + proximity * 0.3;

        if (distance < scale * 1.5 && score > bestScore) {
          bestScore = score;
          best = i;
        }
      });

      if (best >= 0 && bestScore > 0.12) {
        used.add(best);
        const old = this.previous[best];
        const dt = Math.max(30, now - old.updatedAt);
        const predicted = shiftBox(
          old.bbox,
          old.vx,
          old.vy,
          Math.min(dt, 350)
        );

        const alpha = 0.38;
        const smoothBox = box.map(
          (value, i) => predicted[i] * (1 - alpha) + value * alpha
        ) as [number, number, number, number];

        const oldCenter = center(old.bbox);
        const newCenter = center(box);
        const measuredVx = (newCenter.x - oldCenter.x) / dt;
        const measuredVy = (newCenter.y - oldCenter.y) / dt;
        const c = center(smoothBox);

        return {
          id: old.id,
          class: p.class,
          category,
          score: p.score * 0.35 + old.score * 0.65,
          bbox: smoothBox,
          trail: [...old.trail, c].slice(-30),
          vx: old.vx * 0.65 + measuredVx * 0.35,
          vy: old.vy * 0.65 + measuredVy * 0.35,
          updatedAt: now,
          missed: 0,
        };
      }

      const c = center(box);

      return {
        id: this.nextId++,
        class: p.class,
        category,
        score: p.score,
        bbox: box,
        trail: [c],
        vx: 0,
        vy: 0,
        updatedAt: now,
        missed: 0,
      };
    });

    this.previous.forEach((old, i) => {
      if (used.has(i)) return;
      if (now - old.updatedAt > 900) return;

      current.push({
        ...old,
        missed: old.missed + 1,
        score: old.score * 0.96,
      });
    });

    this.previous = current;
    return current;
  }

  getPredicted(): Tracked[] {
    const now = performance.now();

    return this.previous
      .filter((track) => now - track.updatedAt <= 900)
      .map((track) => ({
        ...track,
        bbox: shiftBox(
          track.bbox,
          track.vx,
          track.vy,
          Math.min(now - track.updatedAt, 350)
        ),
      }));
  }

  reset() {
    this.previous = [];
    this.nextId = 1;
  }
}
