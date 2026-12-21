import { useCallback, useEffect, useRef, useState } from 'react';
import UiIcon from './UiIcon';
import type { CSSProperties, MouseEvent } from 'react';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import ThreeOverlay from './ThreeOverlay';
import { ObjectTracker, type Tracked } from './tracker';
const COLORS=['#65dcff','#a78bfa','#f4f7ff','#8df0c2','#ffbd70'];
export default function App(){
 const videoRef=useRef<HTMLVideoElement>(null),canvasRef=useRef<HTMLCanvasElement>(null),inferenceCanvasRef=useRef<HTMLCanvasElement|null>(null),streamRef=useRef<MediaStream|null>(null),modelRef=useRef<cocoSsd.ObjectDetection|null>(null),trackerRef=useRef(new ObjectTracker()),busy=useRef(false),raf=useRef(0),lastFrame=useRef(0),fpsFrames=useRef(0),fpsAt=useRef(performance.now()),renderAt=useRef(0);
 const [running,setRunning]=useState(false),[loading,setLoading]=useState(false),[modelReady,setModelReady]=useState(false),[error,setError]=useState(''),[objects,setObjects]=useState<Tracked[]>([]),[fps,setFps]=useState(0),[mode,setMode]=useState('2D'),[showTrails,setShowTrails]=useState(true),[showLabels,setShowLabels]=useState(true),[confidence,setConfidence]=useState(45),[opacity,setOpacity]=useState(90),[color,setColor]=useState(COLORS[0]),[placements,setPlacements]=useState<Array<{x:number;y:number;kind:string}>>([]),[placementKind,setPlacementKind]=useState('cube'),[selected,setSelected]=useState<number|null>(null),[showSettings,setShowSettings]=useState(true),[landscape,setLandscape]=useState(false);
 const stopCamera=useCallback(()=>{cancelAnimationFrame(raf.current);streamRef.current?.getTracks().forEach(t=>t.stop());streamRef.current=null;if(videoRef.current)videoRef.current.srcObject=null;const canvas=canvasRef.current;const ctx=canvas?.getContext('2d');if(canvas&&ctx)ctx.clearRect(0,0,canvas.width,canvas.height);setRunning(false);setObjects([]);trackerRef.current.reset();},[]);
 const ensureModel=useCallback(async()=>{if(modelRef.current)return;setLoading(true);try{modelRef.current=await cocoSsd.load({base:'lite_mobilenet_v2'});setModelReady(true);}finally{setLoading(false);}},[]);
 const draw=(items:Tracked[],vw:number,vh:number)=>{
  const canvas=canvasRef.current;
  if(!canvas)return;
  const ctx=canvas.getContext('2d');
  if(!ctx)return;
  const rect=canvas.getBoundingClientRect();
  const dpr=Math.min(window.devicePixelRatio||1,1.5);
  const targetWidth=Math.round(rect.width*dpr);
  const targetHeight=Math.round(rect.height*dpr);
  if(canvas.width!==targetWidth||canvas.height!==targetHeight){
    canvas.width=targetWidth;
    canvas.height=targetHeight;
  }
  ctx.setTransform(canvas.width/vw,0,0,canvas.height/vh,0,0);
  ctx.clearRect(0,0,vw,vh);

  items.forEach(o=>{
    const [x,y,w,h]=o.bbox;
    const objectColor=o.category==='vehicle'?'#65aaff':o.category==='person'?'#55e6c1':'#b69aff';
    ctx.strokeStyle=objectColor;
    ctx.globalAlpha=opacity/100;
    ctx.lineWidth=Math.max(2,vw/700);
    ctx.strokeRect(x,y,w,h);

    ctx.font='600 13px ui-monospace, monospace';
    const label=`${o.class.toUpperCase()} ${Math.round(o.score*100)}%`;
    ctx.fillStyle=objectColor;
    ctx.fillRect(x,y-23,Math.max(112,ctx.measureText(label).width+14),22);

    ctx.globalAlpha=1;
    ctx.fillStyle='#080910';
    ctx.fillText(label,x+7,y-8);
    ctx.fillStyle=objectColor;
    ctx.fillText(`#${o.id}`,x+w-34,y-8);

    if(showTrails&&o.trail.length>1){
      ctx.beginPath();
      o.trail.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));
      ctx.strokeStyle=objectColor;
      ctx.globalAlpha=.55;
      ctx.lineWidth=2;
      ctx.stroke();
      ctx.globalAlpha=1;
    }

    if(showLabels){
      ctx.fillStyle='#eaf8ff';
      ctx.font='11px ui-monospace, monospace';
      ctx.fillText(`TRACK ${o.id}`,x,y+h+15);
    }
  });
};
 const loop=useCallback(async()=>{
    raf.current=requestAnimationFrame(loop);

    const video=videoRef.current;
    const model=modelRef.current;

    if(!video||video.readyState<2||!video.videoWidth||!video.videoHeight)return;

    const now=performance.now();

    // Ограничиваем отрисовку максимум 50 FPS.
    const shouldRender=now-renderAt.current>=20;

    if(shouldRender){
      renderAt.current=now;
      fpsFrames.current++;
      if(now-fpsAt.current>=1000){
        setFps(Math.round(fpsFrames.current*1000/(now-fpsAt.current)));
        fpsFrames.current=0;
        fpsAt.current=now;
      }
    }

    // AI работает отдельно от плавной отрисовки.
    if(model&&now-lastFrame.current>=140&&!busy.current){
      lastFrame.current=now;
      busy.current=true;

      try{
        const scale=Math.min(1,640/Math.max(video.videoWidth,video.videoHeight));
        const inferWidth=Math.max(1,Math.round(video.videoWidth*scale));
        const inferHeight=Math.max(1,Math.round(video.videoHeight*scale));

        let inferCanvas=inferenceCanvasRef.current;
        if(!inferCanvas){
          inferCanvas=document.createElement('canvas');
          inferenceCanvasRef.current=inferCanvas;
        }

        if(inferCanvas.width!==inferWidth||inferCanvas.height!==inferHeight){
          inferCanvas.width=inferWidth;
          inferCanvas.height=inferHeight;
        }

        const inferCtx=inferCanvas.getContext('2d');
        if(!inferCtx)throw new Error('Не удалось создать AI canvas.');

        inferCtx.drawImage(video,0,0,inferWidth,inferHeight);

        const predictions=await model.detect(inferCanvas,20,confidence/100);
        const sx=video.videoWidth/inferWidth;
        const sy=video.videoHeight/inferHeight;

        const scaledPredictions=predictions.map(p=>({
          ...p,
          bbox:[
            p.bbox[0]*sx,
            p.bbox[1]*sy,
            p.bbox[2]*sx,
            p.bbox[3]*sy
          ] as [number,number,number,number]
        }));

        const items=trackerRef.current.update(
          scaledPredictions.filter(p=>p.score>=confidence/100)
        );

        setObjects(items);
      }catch(e){
        console.error('AI detection error:',e);
      }finally{
        busy.current=false;
      }
    }
    if(shouldRender){
      draw(
        trackerRef.current.getPredicted(),
        video.videoWidth,
        video.videoHeight
      );
    }
  },[confidence,color,opacity,showTrails,showLabels]);
 const startCamera=async()=>{
   setError('');
   try{
     if(!navigator.mediaDevices?.getUserMedia){
       throw new Error('Браузер не поддерживает доступ к камере.');
     }
     await ensureModel();
     const stream=await navigator.mediaDevices.getUserMedia({
       audio:false,
       video:{
         facingMode:{exact:'environment'},
         width:{ideal:1280},
         height:{ideal:720},
         aspectRatio:{ideal:16/9},
         frameRate:{ideal:30,max:30}
       }
     });
     streamRef.current=stream;
     const video=videoRef.current!;
     video.srcObject=stream;
     await video.play();
     setRunning(true);
     lastFrame.current=0;
   }catch(e){
     const err=e as DOMException;
     setError(
       err.name==='NotAllowedError'
         ?'Доступ к камере запрещён. Разреши его в браузере.'
         :err.name==='NotFoundError'||err.name==='OverconstrainedError'||err.name==='ConstraintNotSatisfiedError'
         ?'Задняя камера не найдена. Веб-камеры и селфи-камера отключены.'
         :err.name==='NotReadableError'
         ?'Камера занята другим приложением.'
         :`Не удалось запустить камеру: ${err.message||'неизвестная ошибка'}`
     );
     stopCamera();
   }
 };
 useEffect(()=>()=>{cancelAnimationFrame(raf.current);streamRef.current?.getTracks().forEach(t=>t.stop());},[]);
 useEffect(()=>{if(running&&videoRef.current?.videoWidth){draw(objects,videoRef.current.videoWidth,videoRef.current.videoHeight);}},[objects,color,opacity,showTrails,showLabels,running]);
 useEffect(()=>{if(running){cancelAnimationFrame(raf.current);raf.current=requestAnimationFrame(loop);}},[running,loop]);
 const place=(e:MouseEvent<HTMLDivElement>)=>{if(mode!=='AR')return;const r=e.currentTarget.getBoundingClientRect();setPlacements(p=>[...p,{x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height,kind:placementKind}]);};
 const fullscreen=()=>{const el=document.querySelector('.viewport') as HTMLElement;el?.requestFullscreen?.();};
 const toggleLandscape=async()=>{
   try{
     if(landscape){
       screen.orientation.unlock();
       setLandscape(false);
       return;
     }
     const viewport=document.querySelector('.viewport') as HTMLElement|null;
     if(viewport&&!document.fullscreenElement){
       await viewport.requestFullscreen();
     }
     await (screen.orientation as ScreenOrientation & {lock:(orientation:'landscape')=>Promise<void>}).lock('landscape');
     setLandscape(true);
   }catch{
     setError('Браузер не разрешил поворот. Открой сайт на телефоне и включи полный экран.');
   }
 };
 const active=objects.find(o=>o.id===selected);
 return <main className="app-shell"><header className="topbar"><div className="brand"><div className="brand-mark"><UiIcon name="scan" size={21} /></div><div><div className="brand-name">INFX <span>VISION</span></div><div className="brand-sub">COMPUTER VISION SYSTEM / 01</div></div></div><div className="top-status"><span className={`status-dot ${running?'live':''}`}/>{running?'SYSTEM LIVE':'SYSTEM STANDBY'}<i/> <span className="local-tag"><UiIcon name="shield" size={13} /> LOCAL PROCESSING</span></div><button className="icon-btn" onClick={()=>setShowSettings(v=>!v)} title="Настройки"><UiIcon name="settings" size={18} /></button></header>
 <section className="workspace"><div className="main-column"><div className="section-head"><div><div className="eyebrow">VISION INTERFACE <span> / </span> LIVE FEED</div><h1>Environment <em>scanner</em></h1></div><div className="feed-meta"><span><span className={`status-dot ${running?'live':''}`}/>{running?'LIVE FEED':'NO SIGNAL'}</span><span> {videoRef.current?.videoWidth||'--'} × {videoRef.current?.videoHeight||'--'}</span></div></div>
 <div className="viewport" onClick={place}><video ref={videoRef} className="camera-feed" muted playsInline/><canvas ref={canvasRef} className="canvas-layer"/><ThreeOverlay enabled={running} objects={objects} width={videoRef.current?.videoWidth||1280} height={videoRef.current?.videoHeight||720} color={color} opacity={opacity/100} mode={mode} placements={placements}/>{!running&&<div className="empty-state"><div className="radar-art"><div className="radar-ring ring-a"/><div className="radar-ring ring-b"/><div className="radar-cross"><UiIcon name="crosshair" size={42} /></div><div className="radar-sweep"/></div><div className="empty-title">VISION INPUT OFFLINE</div><p>Подключи камеру, чтобы запустить локальный AI-анализ.</p><button className="primary-btn" onClick={e=>{e.stopPropagation();startCamera();}} disabled={loading}><UiIcon name="camera" size={17} />{loading?'ЗАГРУЗКА AI MODEL...':'INITIALIZE CAMERA'}</button>{error&&<div className="error-msg"><UiIcon name="close" size={14} />{error}</div>}</div>}{running&&<><div className="viewport-corner tl"/><div className="viewport-corner tr"/><div className="viewport-corner bl"/><div className="viewport-corner br"/><div className="scanline"/><div className="hud-label hud-tl"><UiIcon name="radar" size={13} /> OBJECT TRACKING <b>ACTIVE</b></div><div className="hud-label hud-tr">{mode} OVERLAY <b>ON</b></div><div className="hud-bottom"><span>AI MODEL: COCO-SSD / LITE</span><span>LOCAL INFERENCE</span><span>{objects.length} TARGETS</span></div>{mode==='AR'&&<div className="place-hint"><UiIcon name="cursor" size={14} /> CLICK TO PLACE {placementKind.toUpperCase()}</div>}</>}<button className="fullscreen-btn" onClick={e=>{e.stopPropagation();fullscreen();}} title="Полный экран"><UiIcon name="expand" size={16} /></button></div>
 <div className="toolbar"><div className="mode-switch"><span className="toolbar-label">RENDER MODE</span>{['2D','3D','AR'].map(m=><button key={m} className={mode===m?'mode-active':''} onClick={()=>setMode(m)}>{m}</button>)}</div><div className="toolbar-actions">{mode==='AR'&&<><select value={placementKind} onChange={e=>setPlacementKind(e.target.value)}><option value="cube">Cube</option><option value="sphere">Sphere</option><option value="ring">Ring</option></select><button className="subtle-btn" onClick={()=>setPlacements([])}><UiIcon name="close" size={14} /> CLEAR AR</button></>}<button className="subtle-btn" onClick={toggleLandscape}>↻ {landscape?"UNLOCK ROTATION":"LANDSCAPE"}</button><button className="subtle-btn" onClick={()=>running?stopCamera():startCamera()} disabled={loading}>{running?<><UiIcon name="cameraOff" size={15} /> STOP</>:<><UiIcon name="video" size={15} /> START</>}</button></div></div>
 <div className="metrics"><div className="metric"><span>FRAME RATE</span><strong>{running?fps:'--'} <small>FPS</small></strong></div><div className="metric"><span>DETECTED OBJECTS</span><strong>{objects.length.toString().padStart(2,'0')}</strong></div><div className="metric"><span>AI ENGINE</span><strong className="metric-state">{modelReady?'READY':'STANDBY'}</strong></div><div className="metric"><span>PROCESSING</span><strong className="metric-state">LOCAL</strong></div></div>
 </div>
 <aside className="sidebar">{showSettings&&<section className="panel"><div className="panel-head"><div><div className="eyebrow">CONFIGURATION</div><h2>System controls</h2></div><UiIcon name="settings" size={17} /></div><div className="camera-mode-note">REAR CAMERA ONLY <small>Задняя камера телефона. Веб-камеры отключены.</small></div><div className="control-row"><div><b>Detection threshold</b><small>Minimum confidence score</small></div><strong>{confidence}%</strong></div><input className="range" type="range" min="10" max="95" value={confidence} onChange={e=>setConfidence(+e.target.value)}/><div className="range-labels"><span>10% · SENSITIVE</span><span>95% · STRICT</span></div><div className="control-row"><div><b>Overlay opacity</b><small>Bounding box visibility</small></div><strong>{opacity}%</strong></div><input className="range" type="range" min="15" max="100" value={opacity} onChange={e=>setOpacity(+e.target.value)}/><div className="field-label color-label">OVERLAY COLOR</div><div className="color-options">{COLORS.map(c=><button key={c} className={color===c?'color-selected':''} style={{'--swatch':c} as CSSProperties} onClick={()=>setColor(c)} aria-label={`Цвет ${c}`}/>)}</div><div className="toggle-row"><span><UiIcon name="layers" size={15} /> Motion trails</span><button className={`toggle ${showTrails?'on':''}`} onClick={()=>setShowTrails(v=>!v)}/></div><div className="toggle-row"><span><UiIcon name="target" size={15} /> Object labels</span><button className={`toggle ${showLabels?'on':''}`} onClick={()=>setShowLabels(v=>!v)}/></div></section>}
 <section className="panel detected-panel"><div className="panel-head"><div><div className="eyebrow">LIVE ANALYSIS</div><h2>Detected objects <span className="count-pill">{objects.length}</span></h2></div><UiIcon name="scan" size={17} /></div><div className="object-list">{objects.length===0?<div className="no-objects"><div className="no-objects-icon"><UiIcon name="scan" size={22} /></div><b>No targets detected</b><span>{running?'Move an object into the camera view.':'Start camera to begin scanning.'}</span></div>:objects.slice().sort((a,b)=>b.score-a.score).map(o=><button key={o.id} className={`object-item ${selected===o.id?'selected':''}`} onClick={()=>setSelected(selected===o.id?null:o.id)}><span className="object-icon"><UiIcon name="crosshair" size={16} /></span><span className="object-info"><b>{o.class}</b><small>TRACK ID · #{o.id}</small></span><span className="object-score">{Math.round(o.score*100)}%</span></button>)}</div>{active&&<div className="selected-detail"><div className="eyebrow">SELECTED TARGET #{active.id}</div><div className="detail-grid"><span>CLASS<b>{active.class}</b></span><span>CONFIDENCE<b>{(active.score*100).toFixed(1)}%</b></span><span>TRACK POINTS<b>{active.trail.length}</b></span><span>DEPTH<b>NOT AVAILABLE</b></span></div></div>}</section>
<div className="privacy-note"><UiIcon name="shield" size={17} /><div><b>Privacy by design</b><span>Видео обрабатывается локально. Запись и передача потока отключены.</span></div></div><div className="engine-note"><UiIcon name="cpu" size={14} /> POWERED BY TENSORFLOW.JS <span>·</span> THREE.JS</div></aside></section><footer><span>INFX VISION <b>v1.0.0</b></span><span>EXPERIMENTAL COMPUTER VISION INTERFACE</span><span><UiIcon name="help" size={13} /> NO BIOMETRIC IDENTIFICATION</span></footer></main>
}
