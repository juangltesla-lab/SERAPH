// La voz y los controles manuales escriben en el mismo reloj de la escena.
export function mountLesson(host, spec) {
  const element = (tag, label, parent, css = "") => {
    const node = document.createElement(tag);
    if (label) node.textContent = label;
    node.style.cssText = css;
    parent.append(node);
    return node;
  };
  const root = element("section", "", host, "display:grid;gap:8px;padding:12px;min-width:0;max-width:100%;background:#081522;border:1px solid #254453;border-radius:14px");
  root.dataset.lessonId = spec.id;
  const head = element("div", "", root, "display:flex;align-items:center;flex-wrap:wrap;gap:10px;justify-content:space-between");
  element("strong", spec.title, head, "color:#ffda9c;font-size:clamp(15px,1.7vw,22px)");
  const renderer = element("span", "Interactivo", head, "color:#83dfd3;font-size:13px");
  const stage = element("div", "", root, "position:relative;height:clamp(180px,39dvh,560px);background:#07131d;overflow:hidden");
  const canvas = element("canvas", "", stage, "width:100%;height:100%;display:block");
  canvas.setAttribute("aria-label", spec.title);
  const ctx = canvas.getContext("2d");
  const legend = element("div", spec.legend, root, "font-size:14px;color:#bfd6e8");
  const formula = element("div", spec.equation, root, "font:17px Georgia,serif;color:#83dfd3;overflow-wrap:anywhere");
  const row = element("div", "", root, "display:flex;align-items:center;gap:10px;flex-wrap:wrap");
  const play = element("button", "Pausar", row);
  const reset = element("button", "Reiniciar", row);
  const slider = element("input", "", row, "min-width:110px;flex:1;accent-color:#efba72");
  slider.type="range"; slider.min=0; slider.max=spec.duration; slider.step="any";
  slider.setAttribute("aria-label","Tiempo de la animación");
  const label = element("output", "", row, "color:#ffda9c;font:13px monospace");
  let t=spec.playhead?.t ?? 0, last=performance.now(), playing=spec.playhead?.playing ?? true, frame=0, raf=0, movie=null, switcher;
  const videoMode = () => movie && !movie.hidden;
  function paint() {
    if (!root.isConnected || !spec.frames.length) return false;
    frame=Math.round((spec.frames.length-1)*t/spec.duration);
    const data=spec.frames[frame];
    slider.value=t;
    label.textContent=data.label;
    play.textContent=playing?"Pausar":"Reproducir";
    if (videoMode()) return movie.readyState>=2;
    const w=canvas.clientWidth, h=canvas.clientHeight, d=Math.min(2,devicePixelRatio || 1);
    if (!w || !h) return false;
    if (canvas.width!==Math.round(w*d) || canvas.height!==Math.round(h*d)) {
      canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
    }
    const scale=Math.min(w/13, h/5.3)*d;
    ctx.setTransform(scale,0,0,-scale,w*d/2,h*d/2);
    ctx.clearRect(-w*d/scale,-h*d/scale,2*w*d/scale,2*h*d/scale);
    ctx.lineJoin="round";
    for(const p of data.paths) {
      ctx.strokeStyle=ctx.fillStyle=p.color;
      ctx.lineWidth=2.5*d/scale;
      ctx.beginPath();
      for (const [x,y] of p.points) {
        if(p.dots){ctx.moveTo(x+.105,y);ctx.arc(x,y,.105,0,2*Math.PI);}
        else ctx.lineTo(x,y);
      }
      if(p.dots)ctx.fill();
      if(p.fill){ctx.globalAlpha=.35;ctx.fill();ctx.globalAlpha=1;}
      ctx.stroke();
    }
    return true;
  }
  function tick(now) {
    if (!root.isConnected) return;
    if(videoMode()){
      t=Math.max(0,Math.min(spec.duration,movie.currentTime-.5));
      playing=!movie.paused;
    } else if(playing){
      t=Math.min(spec.duration,t+Math.max(0,now-last)/1000);
      if(t>=spec.duration) playing=false;
    }
    last=now;
    if(playing || frame!==Math.round((spec.frames.length-1)*t/spec.duration) || t===spec.duration && play.textContent==="Pausar") paint();
    raf=requestAnimationFrame(tick);
  }
  async function setTime(value, run) {
    if(value!=null && (!Number.isFinite(value)||value<0||value>spec.duration))return false;
    if(value!=null)t=value;
    else if(run && t>=spec.duration)t=0;
    if(run!=null)playing=Boolean(run);
    last=performance.now();
    if(videoMode()){
      movie.currentTime=t+.5;
      if(playing)await movie.play();else movie.pause();
      if(movie.seeking)await new Promise(resolve=>{
        const done=()=>{clearTimeout(timer);movie.removeEventListener("seeked",done);resolve();};
        const timer=setTimeout(done,1200);
        movie.addEventListener("seeked",done);
      });
      if(movie.seeking || Math.abs(movie.currentTime-(t+.5))>.12 && !playing)return false;
    }
    return paint();
  }
  play.onclick=()=>setTime(null,!playing);
  reset.onclick=()=>setTime(0,true);
  slider.oninput=()=>setTime(Number(slider.value),false);
  const observer=new ResizeObserver(paint);observer.observe(stage);
  raf=requestAnimationFrame(tick);
  function toggle(useVideo) {
    movie.hidden=!useVideo;canvas.style.display=useVideo?"none":"block";
    renderer.textContent=useVideo?"Manim · 720p":"Interactivo";
    switcher.textContent=useVideo?"Vista interactiva":"Ver Manim";
    legend.hidden=formula.hidden=useVideo;
    if(!useVideo)movie.pause();
  }
  async function showFilm(url, restore=false) {
    if(!root.isConnected || !/^\/api\/lessons\/[0-9a-f]{24}\.mp4$/.test(url))return false;
    if(!movie){
      spec.filmUrl=url;
      movie=element("video","",stage,"width:100%;height:100%;object-fit:contain");
      movie.muted=true;movie.playsInline=true;movie.hidden=true;
      switcher=element("button","Ver Manim",head);
      switcher.onclick=()=>{toggle(!videoMode());void setTime(t,playing);};
    }
    try{
      movie.src=url;
      await new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>reject(new Error("timeout")),6000);
        movie.onloadeddata=()=>{clearTimeout(timer);resolve();};
        movie.onerror=()=>{clearTimeout(timer);reject(new Error("video"));};
      });
      if(!root.isConnected)return false;
      toggle(true);
      if(!restore){t=0;playing=true;}
      if(restore && t>0) movie.currentTime=t+.5;
      if(playing)await movie.play();
      else paint();
      await new Promise(resolve=>requestAnimationFrame(resolve));
      return root.isConnected && movie.videoWidth>0 && !movie.paused && paint();
    }catch{ toggle(false); switcher.hidden=true; spec.filmUrl=null; paint(); return false; }
  }
  if(spec.filmUrl && spec.playhead?.film)void showFilm(spec.filmUrl,true);
  return {id:spec.id, duration:spec.duration, paint, showFilm, setTime,
    state:()=>({t,playing,frame,visible:root.isConnected && root.getClientRects().length>0}),
    destroy(){spec.playhead={t,playing,film:Boolean(videoMode())};cancelAnimationFrame(raf);observer.disconnect();movie?.pause();}};
}
