const el = id => document.getElementById(id);
const messages = {
  NotFoundError:"El navegador no encontró una cámara. Conectá una y pulsá Buscar cámaras.",
  DevicesNotFoundError:"El navegador no encontró una cámara. Conectá una y pulsá Buscar cámaras.",
  NotAllowedError:"Permiso de cámara denegado. Podés habilitarlo en los permisos del sitio.",
  SecurityError:"El navegador bloqueó el acceso a la cámara.",
  NotReadableError:"No se pudo leer la cámara. Revisá si otra aplicación la está usando.",
  OverconstrainedError:"La cámara elegida ya no está disponible. Elegí otra en la lista.",
  AbortError:"Se interrumpió la conexión con la cámara."
};

export function configureCamera({render,deviceMetric}) {
  const devices=navigator.mediaDevices, select=el("camera-select"), video=el("video");
  let stream=null, opening=false, taking=false, edge=448, enumeration=0, access=0;
  let timer=0, last=null;
  const sample=document.createElement("canvas");sample.width=48;sample.height=36;
  const pixels=sample.getContext("2d",{willReadFrequently:true});
  function summary(text) { if (el("camera-summary")) el("camera-summary").textContent=text; }

  function stopTracking() {
    clearInterval(timer);timer=0;last=null;el("track-marker").hidden=true;
    el("tracking-status").textContent=el("track").checked?"Seguimiento en espera de vídeo.":"Seguimiento local desactivado.";
  }
  function track() {
    const camSheet = el("sheet-camera") || el("panel-camera");
    if(!stream||video.readyState<2||!video.videoWidth||!pixels||document.hidden||(camSheet && camSheet.hidden)){last=null;el("track-marker").hidden=true;return;}
    pixels.drawImage(video,0,0,48,36);
    const rgba=pixels.getImageData(0,0,48,36).data;
    const gray=new Uint8Array(48*36);
    let weight=0,xWeighted=0,yWeighted=0,changed=0;
    for(let i=0;i<gray.length;i++) {
      gray[i]=(rgba[i*4]+2*rgba[i*4+1]+rgba[i*4+2])>>2;
      const delta=last?Math.abs(gray[i]-last[i]):0;
      if(delta>25){weight+=delta;xWeighted+=(i%48+.5)*delta;yWeighted+=(Math.floor(i/48)+.5)*delta;changed++;}
    }
    last=gray;
    const visible=changed>7 && changed<gray.length*.55;
    const marker=el("track-marker");marker.hidden=!visible;
    if(!visible)return;
    const scale=Math.min(video.clientWidth/video.videoWidth,video.clientHeight/video.videoHeight);
    const w=video.videoWidth*scale,h=video.videoHeight*scale;
    marker.style.left=((video.clientWidth-w)/2+w*xWeighted/(48*weight))+"px";
    marker.style.top=((video.clientHeight-h)/2+h*yWeighted/(36*weight))+"px";
  }
  function startTracking(){
    stopTracking();
    if(stream&&el("track").checked){
      el("tracking-status").textContent="Movimiento entre fotogramas · cálculo local.";
      timer=setInterval(track,200);
    }
  }
  function off(message="Apagada") {
    access++;if(stream){for(const t of stream.getTracks()){t.onended=null;t.stop();}}
    stream=null;video.srcObject=null;video.hidden=true;el("viewfinder").hidden=false;
    el("cam-state").textContent=message;el("capture").disabled=true;el("cam").textContent="Encender cámara";stopTracking();
    summary(message==="Apagada"?"Apagada":message.includes("desconectó")?"Desconectada":message.includes("no encontró")?"Sin cámara":message.includes("denegado")?"Sin permiso":message.includes("Abriendo")?"Abriendo":"Sin vídeo");
  }
  async function enumerate(report=false) {
    if(!devices?.enumerateDevices){el("cam-state").textContent="Este navegador no ofrece acceso a cámaras.";el("cam").disabled=true;return;}
    const version=++enumeration;
    try{
      const found=(await devices.enumerateDevices()).filter(d=>d.kind==="videoinput");
      if(version!==enumeration)return;
      const chosen=select.value, trackId=stream?.getVideoTracks()[0]?.getSettings().deviceId;
      const options=[new Option("Cámara predeterminada","")];
      found.forEach((device,index)=>{if(device.deviceId)options.push(new Option(device.label||"Cámara "+(index+1),device.deviceId));});
      select.replaceChildren(...options);
      if(options.some(o=>o.value===chosen)) select.value=chosen;
      if(trackId && options.some(o=>o.value===trackId))select.value=trackId;
      if(stream && trackId && found.some(d=>d.deviceId) && !found.some(d=>d.deviceId===trackId))off("La cámara se desconectó.");
      else if(report&&!stream&&!opening){
        el("cam-state").textContent=found.length ? "Cámara disponible · apagada" : "Sin cámaras visibles. Conectá una cámara o revisá los permisos.";
      }
    } catch {if(report&&!stream)el("cam-state").textContent="No se pudo consultar la lista de cámaras. Revisá los permisos del navegador.";}
  }
  async function open() {
    if(opening)return;
    const started=performance.now();opening=true;el("cam").disabled=select.disabled=true;
    off("Abriendo cámara…");
    const version=access;
    try {
      const constraints={width:{ideal:960},height:{ideal:720}};
      if(select.value)constraints.deviceId={exact:select.value};
      const acquired=await devices.getUserMedia({audio:false,video:constraints});
      if(version!==access){acquired.getTracks().forEach(t=>t.stop());return;}
      stream=acquired;video.srcObject=stream;
      stream.getVideoTracks()[0].onended=()=>{off("La cámara se desconectó.");enumerate();};
      await video.play();
      if(version!==access)return;
      if(!video.videoWidth||!video.videoHeight)throw new DOMException("Sin fotograma","NotReadableError");
      video.hidden=false;el("viewfinder").hidden=true;el("cam-state").textContent="Vista previa activa";el("cam").textContent="Apagar cámara";
      summary("Activa");
      el("capture").disabled=taking;startTracking();deviceMetric("apertura_camara",started);await enumerate();
    } catch(error) {
      if(version===access){deviceMetric("apertura_camara",started,error);off(messages[error.name]||"No se pudo abrir la cámara.");await enumerate();}
    } finally {opening=false;el("cam").disabled=select.disabled=false;}
  }
  el("cam").onclick=()=>{if(stream)off();else open();};
  select.onchange=()=>{if(stream)open();};
  el("refresh-cameras").onclick=()=>enumerate(true);
  devices?.addEventListener("devicechange",()=>enumerate(true));
  el("track").onchange=startTracking;
  el("photo-form").onsubmit=async e=>{
    e.preventDefault();if(!stream||taking||video.readyState<2)return;
    taking=true;el("capture").disabled=true;const panel=el("vision"),started=performance.now();
    panel.hidden=false;panel.textContent="Analizando captura…";
    try {
      const frame=document.createElement("canvas"), scale=Math.min(1,edge/Math.max(video.videoWidth,video.videoHeight));
      frame.width=Math.round(video.videoWidth*scale);frame.height=Math.round(video.videoHeight*scale);
      frame.getContext("2d").drawImage(video,0,0,frame.width,frame.height);
      const blob=await new Promise(resolve=>frame.toBlob(resolve,"image/jpeg",.84));
      if(!blob)throw Error("No se pudo obtener un JPEG.");
      deviceMetric("captura_navegador",started);
      const form=new FormData();form.set("image",blob,"captura.jpg");form.set("question",el("visual-question").value);
      const response=await fetch("/api/vision",{method:"POST",body:form}); const result=await response.json();
      if(!response.ok)throw Error(typeof result.detail==="string"?result.detail:"Falló el análisis visual.");
      panel.replaceChildren();render(panel,result);
    }catch(error){panel.textContent="Error de captura. "+error.message;}
    finally{taking=false;el("capture").disabled=!stream;}
  };
  if(devices?.getUserMedia)open();
  else enumerate(true);
  window.addEventListener("pagehide",()=>off());
  return {setEdge(value){if(Number.isInteger(value)&&value>0)edge=value;}};
}
