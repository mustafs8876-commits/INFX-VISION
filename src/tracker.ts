import type { DetectedObject } from '@tensorflow-models/coco-ssd';
export type Tracked = { id: number; class: string; score: number; bbox: [number, number, number, number]; trail: Array<{x:number;y:number}> };
const center = (b: number[]) => ({ x: b[0] + b[2] / 2, y: b[1] + b[3] / 2 });
const iou = (a: number[], b: number[]) => { const x1=Math.max(a[0],b[0]), y1=Math.max(a[1],b[1]), x2=Math.min(a[0]+a[2],b[0]+b[2]), y2=Math.min(a[1]+a[3],b[1]+b[3]); const inter=Math.max(0,x2-x1)*Math.max(0,y2-y1); return inter/(a[2]*a[3]+b[2]*b[3]-inter+1e-6); };
export class ObjectTracker {
  private nextId=1; private previous: Tracked[]=[];
  update(predictions: DetectedObject[]): Tracked[] {
    const used=new Set<number>();
    const current=predictions.map(p=>{ const box=p.bbox as [number,number,number,number]; let best=-1, score=0; this.previous.forEach((old,i)=>{ if(!used.has(i)&&old.class===p.class){const s=iou(old.bbox,box); if(s>score){score=s;best=i;}}});
      if(best>=0&&score>0.18){used.add(best);const old=this.previous[best], c=center(box);return {id:old.id,class:p.class,score:p.score,bbox:box,trail:[...old.trail,{x:c.x,y:c.y}].slice(-24)};}
      const c=center(box);return {id:this.nextId++,class:p.class,score:p.score,bbox:box,trail:[{x:c.x,y:c.y}]}; });
    this.previous=current; return current;
  }
  reset(){this.previous=[];this.nextId=1;}
}
