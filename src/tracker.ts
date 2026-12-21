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

const shiftBox = (
  box: [number, number, number, number],
  vx: number,
  vy: number,
  dt: number
): [number, number, number, number] => [
  box[0] + vx * dt,
  box[1] + vy * dt,
  box[2],
  box[3],
];

const iou = (
  a: [number, number, number, number],
  b: [number, number, number, number]
): number => {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const y2 = Math.min(a[1] + a[3], b[1] + b[3]);

  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;

  return inter / (union + 1e-6);
};

export class ObjectTracker {
  private nextId = 1;
  private previous: TrackState[] = [];

  update(predictions: DetectedObject[]): Tracked[] {
    const now = performance.now();
    const used = new Uint8Array(this.previous.length);
    const current: TrackState[] = [];

    for (let pIndex = 0; pIndex < predictions.length; pIndex++) {
      const prediction = predictions[pIndex];
      const box = prediction.bbox as [number, number, number, number];

      let best = -1;
      let bestScore = 0;

      const centerX = box[0] + box[2] * 0.5;
      const centerY = box[1] + box[3] * 0.5;
      const scale = Math.max(55, Math.hypot(box[2], box[3]) * 0.9);

      for (let i = 0; i < this.previous.length; i++) {
        const old = this.previous[i];

        if (used[i] || old.class !== prediction.class) continue;

        const dt = Math.min(now - old.updatedAt, 350);
        const predicted = shiftBox(old.bbox, old.vx, old.vy, dt);

        const overlap = iou(predicted, box);
        const dx = predicted[0] + predicted[2] * 0.5 - centerX;
        const dy = predicted[1] + predicted[3] * 0.5 - centerY;
        const distance = Math.sqrt(dx * dx + dy * dy);

        if (distance >= scale * 1.5) continue;

        const proximity = Math.max(0, 1 - distance / scale);
        const score = overlap * 0.7 + proximity * 0.3;

        if (score > bestScore) {
          bestScore = score;
          best = i;
        }
      }

      if (best >= 0 && bestScore > 0.12) {
        used[best] = 1;

        const old = this.previous[best];
        const dt = Math.max(30, now - old.updatedAt);

        const predicted = shiftBox(
          old.bbox,
          old.vx,
          old.vy,
          Math.min(dt, 350)
        );

        const alpha = 0.38;
        const inverseAlpha = 1 - alpha;

        const smoothBox: [number, number, number, number] = [
          predicted[0] * inverseAlpha + box[0] * alpha,
          predicted[1] * inverseAlpha + box[1] * alpha,
          predicted[2] * inverseAlpha + box[2] * alpha,
          predicted[3] * inverseAlpha + box[3] * alpha,
        ];

        const oldCenterX = old.bbox[0] + old.bbox[2] * 0.5;
        const oldCenterY = old.bbox[1] + old.bbox[3] * 0.5;

        const measuredVx = (centerX - oldCenterX) / dt;
        const measuredVy = (centerY - oldCenterY) / dt;

        const trail = old.trail.slice(-29);
        trail.push({
          x: smoothBox[0] + smoothBox[2] * 0.5,
          y: smoothBox[1] + smoothBox[3] * 0.5,
        });

        current.push({
          id: old.id,
          class: prediction.class,
          category: getCategory(prediction.class),
          score: prediction.score * 0.35 + old.score * 0.65,
          bbox: smoothBox,
          trail,
          vx: old.vx * 0.65 + measuredVx * 0.35,
          vy: old.vy * 0.65 + measuredVy * 0.35,
          updatedAt: now,
          missed: 0,
        });
      } else {
        current.push({
          id: this.nextId++,
          class: prediction.class,
          category: getCategory(prediction.class),
          score: prediction.score,
          bbox: [box[0], box[1], box[2], box[3]],
          trail: [{
            x: centerX,
            y: centerY,
          }],
          vx: 0,
          vy: 0,
          updatedAt: now,
          missed: 0,
        });
      }
    }

    for (let i = 0; i < this.previous.length; i++) {
      if (used[i]) continue;

      const old = this.previous[i];

      if (now - old.updatedAt > 900) continue;

      current.push({
        ...old,
        missed: old.missed + 1,
        score: old.score * 0.96,
      });
    }

    this.previous = current;
    return current;
  }

  getPredicted(): Tracked[] {
    const now = performance.now();
    const result: Tracked[] = [];

    for (let i = 0; i < this.previous.length; i++) {
      const track = this.previous[i];
      const elapsed = now - track.updatedAt;

      if (elapsed > 900) continue;

      result.push({
        ...track,
        bbox: shiftBox(
          track.bbox,
          track.vx,
          track.vy,
          Math.min(elapsed, 350)
        ),
      });
    }

    return result;
  }

  reset() {
    this.previous = [];
    this.nextId = 1;
  }
}
