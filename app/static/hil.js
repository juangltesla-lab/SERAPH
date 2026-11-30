/** Consola de la planta HIL. Las imágenes y las cifras vienen de la misma simulación. */
export function createHilBench() {
  let section, socket, mode, ports, refresh, start, halt, status, scene, eye;
  let motion, feedback, electrical, timing, angles, speech, voice;
  let speechId = 0, utterance = null;

  function element(tag, value, parent) {
    const node = document.createElement(tag);
    if (value) node.textContent = value;
    if (parent) parent.append(node);
    return node;
  }
  function camera(parent, label) {
    const figure = element("figure", "", parent);
    const img = element("img", "", figure);
    img.alt = label;
    img.hidden = true;
    element("figcaption", label, figure);
    return img;
  }
  function controls() {
    mode.disabled = Boolean(socket);
    ports.disabled = Boolean(socket) || mode.value !== "usb";
    refresh.disabled = Boolean(socket);
    start.disabled = Boolean(socket) || (mode.value === "usb" && !ports.value);
    halt.disabled = !socket;
  }
  async function discover() {
    try {
      const response = await fetch("/api/hil/ports");
      if (!response.ok) throw Error("El servidor no pudo enumerar los puertos.");
      const data = await response.json();
      const previous = ports.value;
      ports.replaceChildren(new Option("Elegí el puerto de tu placa", ""));
      for (const p of data.ports) ports.add(new Option(p.device + " · " + p.description, p.device));
      if ([...ports.options].some(x => x.value === previous)) ports.value = previous;
    } catch (err) { status.textContent = err.message; }
    controls();
  }
  function clearReadings() {
    for (const node of [scene, eye]) { node.hidden = true; node.removeAttribute("src"); }
    for (const node of [motion, feedback, electrical, timing, speech]) node.textContent = "—";
    for (const row of angles.rows) for (const cell of [...row.cells].slice(1)) cell.textContent = "—";
  }
  function stop() {
    if (!section) return;
    const active = socket;
    socket = null;
    if (active) {
      active.close();
      status.textContent = "Banco detenido";
      clearReadings();
    }
    if (utterance) window.speechSynthesis?.cancel();
    utterance = null;
    controls();
  }
  function vector(values) { return values.map(v => Number(v).toFixed(2)).join(" / "); }
  function update(msg) {
    const s = msg.state;
    status.textContent = s.status + (msg.camera_error ? " · " + msg.camera_error : "");
    for (const [key, node] of [["scene", scene], ["eye", eye]]) {
      node.hidden = !msg.views[key];
      if (msg.views[key]) node.src = "data:image/jpeg;base64," + msg.views[key];
    }
    motion.textContent = "XYZ (m) " + vector(s.position_m) + " · contactos " + s.contacts +
      " · trabajo mecánico positivo " + s.mechanical_work_j.toFixed(2) + " J · LED " + (s.led ? "encendido" : "apagado");
    feedback.textContent = "Distancia frontal " + (s.range_m === null ? "sin retorno" : s.range_m.toFixed(3) + " m") +
      " · acelerómetro (m/s²) " + vector(s.accel_m_s2) + " · giroscopio (rad/s) " + vector(s.gyro_rad_s) +
      " · nivel acústico relativo I/D " + vector(s.mic_rel);
    const measured = Object.entries(s.measured);
    electrical.textContent = measured.length ? measured.map(([k, v]) => k + " = " + v).join(" · ") : "Sin muestras físicas recibidas";
    timing.textContent = "t = " + s.t_s.toFixed(2) + " s · tiempo simulado/real " + s.rtf.toFixed(2) +
      " · latencia USB ida y vuelta " + (s.rtt_ms === null ? "—" : s.rtt_ms + " ms") +
      " · retraso máximo reciente " + s.lag_max_ms + " ms · pasos omitidos " + s.skipped_ticks +
      " · tramas rechazadas " + s.invalid_frames;
    for (let j = 0; j < angles.rows.length; j++) {
      const values = [s.command_deg[j], s.angle_deg[j], s.speed_rad_s[j], s.accel_rad_s2[j], s.torque_nm[j]];
      values.forEach((v, i) => { angles.rows[j].cells[i + 1].textContent = Number(v).toFixed(2); });
    }
    if (s.speech_id > speechId) {
      speechId = s.speech_id;
      speech.textContent = s.speech;
      if (voice.checked && window.speechSynthesis) {
        const item = new SpeechSynthesisUtterance(s.speech);
        utterance = item;
        item.lang = "es";
        item.onend = () => { if (utterance === item) utterance = null; };
        window.speechSynthesis.speak(item);
      }
    }
  }
  function connect() {
    clearReadings();
    speechId = 0;
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/hil");
    socket = ws;
    controls();
    status.textContent = "Abriendo banco…";
    let error = "";
    ws.onopen = () => ws.send(JSON.stringify({ mode: mode.value, port: ports.value }));
    ws.onmessage = e => {
      if (socket !== ws) return;
      const msg = JSON.parse(e.data);
      if (msg.type === "error") { error = msg.message; status.textContent = error; }
      else if (msg.type === "frame") update(msg);
    };
    ws.onerror = () => { error = "El servidor HIL no está disponible."; };
    ws.onclose = () => {
      if (socket !== ws) return;
      stop();
      status.textContent = error || "Conexión de banco cerrada";
    };
  }
  function mount(parent) {
    if (section) { parent.append(section); return; }
    section = element("section", "", parent);
    section.className = "lab-card hil-bench";
    const bar = element("div", "", section);
    bar.className = "hil-controls";
    mode = element("select", "", bar);
    mode.setAttribute("aria-label", "Controlador del banco");
    mode.add(new Option("Controlador por software", "software"));
    mode.add(new Option("Placa física por USB", "usb"));
    ports = element("select", "", bar);
    ports.setAttribute("aria-label", "Puerto de la placa");
    refresh = element("button", "Actualizar puertos", bar);
    start = element("button", "Iniciar banco", bar);
    halt = element("button", "Detener", bar);
    status = element("p", "Banco detenido", section);
    status.setAttribute("role", "status");
    const gallery = element("div", "", section);
    gallery.className = "hil-cameras";
    scene = camera(gallery, "Robot y entorno · cámara virtual");
    eye = camera(gallery, "Primera persona · cámara virtual");
    const data = element("dl", "", section);
    function field(name) { element("dt", name, data); return element("dd", "—", data); }
    motion = field("Cuerpo simulado");
    feedback = field("Sensores virtuales");
    electrical = field("Entradas medidas por la placa");
    timing = field("Reloj y enlace");
    speech = field("Mensaje del controlador");
    const label = element("label", "", section);
    voice = element("input", "", label);
    voice.type = "checkbox";
    voice.disabled = !window.speechSynthesis;
    label.append(" Leer mensajes con la voz del navegador");
    const scroll = element("div", "", section);
    scroll.className = "hil-table";
    const table = element("table", "", scroll);
    element("caption", "Articulaciones simuladas", table);
    const headings = table.createTHead().insertRow();
    for (const title of ["Eje", "Consigna °", "Ángulo °", "Vel. rad/s", "Acel. rad/s²", "Par N·m"]) element("th", title, headings);
    angles = table.createTBody();
    for (const joint of ["Cadera DI", "Rodilla DI", "Cadera DD", "Rodilla DD", "Cadera TI", "Rodilla TI", "Cadera TD", "Rodilla TD", "Cuello"]) {
      const row = angles.insertRow();
      element("th", joint, row);
      for (let i = 0; i < 5; i++) row.insertCell().textContent = "—";
    }
    mode.onchange = ports.onchange = controls;
    refresh.onclick = discover; start.onclick = connect; halt.onclick = stop;
    controls();
    void discover();
  }
  return { mount, stop };
}
