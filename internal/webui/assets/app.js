const $ = (id) => document.getElementById(id);
const state = {
  width: 0, height: 0, generation: 0, frame: null, selected: null, speciesColors:null,
  recording: false, recorder: null, chunks: [], frameCount: 0, fpsAt: 0,
  zoom: 1, panX: 0, panY: 0, dragging: false, dragMoved: false,
  lastPointerX: 0, lastPointerY: 0, quickbarCollapsed: false, uiHidden: false,
  runtimeTimer: null, lastRuntimeSend: 0, lastFrameGeneration: -1
};
const canvas = $('aquarium');
const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: true });
let program = null, texture = null, vao = null, uniforms = {}, textureWidth = 0, textureHeight = 0;
let pollBusy = false, statusBusy = false;

async function request(path, options = {}) {
  const response = await fetch(path, { cache: 'no-store', ...options, headers: { ...(options.headers || {}) } });
  const type = response.headers.get('content-type') || '';
  const body = type.includes('application/json') ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body?.error || body || `HTTP ${response.status}`);
  return body;
}
function post(path, data = {}) { return request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }); }
function toast(message) { const el = $('toast'); el.textContent = message; el.classList.add('show'); clearTimeout(toast.timer); toast.timer = setTimeout(() => el.classList.remove('show'), 2800); }
function fmtBytes(n) { if (n < 1024) return `${n} Б`; const units=['КБ','МБ','ГБ','ТБ']; let v=n/1024,i=0; while(v>=1024&&i<units.length-1){v/=1024;i++;} return `${v.toFixed(2)} ${units[i]}`; }
function hexRGB(hex) { const n = Number.parseInt(hex.slice(1),16); return [(n>>16&255)/255,(n>>8&255)/255,(n&255)/255]; }

const vertexShader = `#version 300 es
in vec2 a_position;
out vec2 v_uv;
void main(){ v_uv=a_position*0.5+0.5; gl_Position=vec4(a_position,0.0,1.0); }`;
const fragmentShader = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;
uniform sampler2D u_field;
uniform vec2 u_grid;
uniform float u_zoom;
uniform vec2 u_pan;
uniform float u_gridLines;
uniform float u_cellPx;
uniform float u_selected;
uniform int u_energyMode;
uniform float u_glow;
uniform vec3 u_aliveColor;
uniform vec3 u_deadColor;
uniform vec3 u_speciesColors[8];
void main(){
  vec2 uv=(v_uv-0.5)/u_zoom+0.5+u_pan;
  if(uv.x<0.0||uv.y<0.0||uv.x>=1.0||uv.y>=1.0){outColor=vec4(0.018,0.035,0.052,1.0);return;}
  vec2 topUV=vec2(uv.x,1.0-uv.y);
  vec2 pos=topUV*u_grid;
  vec2 cell=floor(pos);
  vec2 local=fract(pos);
  vec2 sampleUV=vec2((cell.x+0.5)/u_grid.x,(cell.y+0.5)/u_grid.y);
  vec3 data=texture(u_field,sampleUV).rgb;
  // RGB8 textures expose bytes normalized to 0..1. The wire format stores
  // alive as a compact 0/1 byte, so decode it back to a binary mask.
  float alive=step(0.5,data.r*255.0);
  float energy=data.g;
  float species=floor(data.b*255.0+0.5);
  vec3 speciesColor=u_speciesColors[int(clamp(species,0.0,7.0))];
  vec3 speciesBase=mix(u_aliveColor,speciesColor,0.82);
  vec3 color=mix(u_deadColor,speciesBase,alive);
  if(u_energyMode==1 && alive>0.5){
    // Encode energy as brightness/tint without discarding the species hue.
    float brightness=mix(0.32,1.12,energy);
    vec3 energyTint=mix(vec3(0.22,0.36,0.92),vec3(0.86,1.0,0.58),energy);
    vec3 energyColor=speciesBase*brightness;
    color=mix(energyColor,energyColor*energyTint,0.16);
  }
  if(alive>0.5 && u_glow>0.001){
    float edge=min(min(local.x,1.0-local.x),min(local.y,1.0-local.y));
    float halo=smoothstep(0.0,0.5,edge)*u_glow*0.20;
    color+=color*halo;
  }
  if(u_gridLines>0.5 && u_cellPx>3.0){
    float line=min(min(local.x,1.0-local.x),min(local.y,1.0-local.y));
    float width=min(0.12,1.0/max(u_cellPx,1.0));
    if(line<width) color=mix(color,vec3(0.22,0.34,0.43),0.34);
  }
  float id=cell.y*u_grid.x+cell.x;
  if(u_selected>=0.0 && abs(id-u_selected)<0.5){
    float edge=min(min(local.x,1.0-local.x),min(local.y,1.0-local.y));
    if(edge<0.07) color=vec3(0.98,0.88,0.48);
  }
  outColor=vec4(color,1.0);
}`;
function compileShader(type, source) {
  const shader=gl.createShader(type); gl.shaderSource(shader,source); gl.compileShader(shader);
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader)||'shader compile failed');
  return shader;
}
function initGL() {
  if(!gl){ $('canvas-overlay').textContent='WebGL 2 не поддерживается этим браузером'; return false; }
  const vs=compileShader(gl.VERTEX_SHADER,vertexShader), fs=compileShader(gl.FRAGMENT_SHADER,fragmentShader);
  program=gl.createProgram();gl.attachShader(program,vs);gl.attachShader(program,fs);gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program)||'shader link failed');
  vao=gl.createVertexArray();gl.bindVertexArray(vao);
  const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
  const pos=gl.getAttribLocation(program,'a_position');gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0);
  texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.useProgram(program);gl.bindVertexArray(vao);
  uniforms={field:gl.getUniformLocation(program,'u_field'),grid:gl.getUniformLocation(program,'u_grid'),zoom:gl.getUniformLocation(program,'u_zoom'),pan:gl.getUniformLocation(program,'u_pan'),gridLines:gl.getUniformLocation(program,'u_gridLines'),cellPx:gl.getUniformLocation(program,'u_cellPx'),selected:gl.getUniformLocation(program,'u_selected'),energyMode:gl.getUniformLocation(program,'u_energyMode'),glow:gl.getUniformLocation(program,'u_glow'),aliveColor:gl.getUniformLocation(program,'u_aliveColor'),deadColor:gl.getUniformLocation(program,'u_deadColor'),speciesColors:gl.getUniformLocation(program,'u_speciesColors[0]')};
  gl.uniform1i(uniforms.field,0);gl.clearColor(0.018,0.035,0.052,1);
  return true;
}
function viewMetrics() {
  const rect=$('stage').getBoundingClientRect();
  const ratio=state.width&&state.height?state.width/state.height:1;
  let w=rect.width,h=rect.height;
  if(w/h>ratio) w=h*ratio; else h=w/ratio;
  return {left:(rect.width-w)/2,top:(rect.height-h)/2,width:w,height:h,cellPx:w/Math.max(1,state.width)*state.zoom};
}
function render() {
  if(!gl||!state.frame||!program)return;
  const dpr=Math.min(window.devicePixelRatio||1,2);const rect=$('stage').getBoundingClientRect();
  const displayW=Math.max(1,Math.floor(rect.width*dpr)),displayH=Math.max(1,Math.floor(rect.height*dpr));
  if(canvas.width!==displayW||canvas.height!==displayH){canvas.width=displayW;canvas.height=displayH;}
  gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT);
  const m=viewMetrics();const x=Math.floor(m.left*dpr),y=Math.floor((rect.height-m.top-m.height)*dpr),w=Math.max(1,Math.floor(m.width*dpr)),h=Math.max(1,Math.floor(m.height*dpr));
  gl.viewport(x,y,w,h);gl.useProgram(program);gl.bindVertexArray(vao);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.uniform2f(uniforms.grid,state.width,state.height);gl.uniform1f(uniforms.zoom,state.zoom);gl.uniform2f(uniforms.pan,state.panX,state.panY);
  gl.uniform1f(uniforms.gridLines,$('grid-lines').checked?1:0);gl.uniform1f(uniforms.cellPx,m.cellPx);
  gl.uniform1f(uniforms.selected,state.selected===null?-1:state.selected);gl.uniform1i(uniforms.energyMode,$('energy-color').checked?1:0);gl.uniform1f(uniforms.glow,Number($('glow').value));
  gl.uniform3fv(uniforms.aliveColor,hexRGB($('alive-color').value));gl.uniform3fv(uniforms.deadColor,hexRGB($('dead-color').value));gl.uniform3fv(uniforms.speciesColors,new Float32Array(state.speciesColors||[0.40,0.84,0.65,0.42,0.62,0.98,1.0,0.36,0.48,0.8,0.7,0.4,0.8,0.7,0.4,0.8,0.7,0.4,0.8,0.7,0.4,0.8,0.7,0.4]));
  gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
}
function uploadFrame(buffer) {
  const view=new DataView(buffer);if(buffer.byteLength<20||!['NLF1','NLF2'].includes(String.fromCharCode(...new Uint8Array(buffer,0,4))))throw new Error('bad frame format');
  const format=String.fromCharCode(...new Uint8Array(buffer,0,4));const generation=Number(view.getBigUint64(4,true)),width=view.getUint32(12,true),height=view.getUint32(16,true),n=width*height;
  const stride=format==='NLF2'?3:2;if(buffer.byteLength!==20+n*stride)throw new Error('bad frame size');
  let bytes;if(stride===3)bytes=new Uint8Array(buffer,20);else{bytes=new Uint8Array(n*3);const old=new Uint8Array(buffer,20);for(let i=0;i<n;i++){bytes[i*3]=old[i*2];bytes[i*3+1]=old[i*2+1];bytes[i*3+2]=0;}}
  if(state.width!==width||state.height!==height){state.width=width;state.height=height;state.selected=null;state.zoom=1;state.panX=0;state.panY=0;}
  state.frame={generation,width,height,bytes};state.generation=generation;
  gl.bindTexture(gl.TEXTURE_2D,texture);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  if(textureWidth!==width||textureHeight!==height){
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB8,width,height,0,gl.RGB,gl.UNSIGNED_BYTE,null);
    textureWidth=width;textureHeight=height;
  }
  gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,width,height,gl.RGB,gl.UNSIGNED_BYTE,bytes);
  $('dimensions').textContent=`${width.toLocaleString()} × ${height.toLocaleString()}`;$('canvas-overlay').hidden=true;
  render();
}
async function pollFrame() {
  if(pollBusy)return;pollBusy=true;
  try{const res=await fetch('/api/frame',{cache:'no-store'});if(!res.ok)throw new Error(`frame HTTP ${res.status}`);const b=await res.arrayBuffer();uploadFrame(b);
    state.frameCount++;const now=performance.now();if(now-state.fpsAt>=1000){$('fps-label').textContent=`UI ${state.frameCount} FPS`;state.frameCount=0;state.fpsAt=now;}
  }catch(e){$('canvas-overlay').textContent=`Нет данных: ${e.message}`;$('canvas-overlay').hidden=false;}finally{pollBusy=false;}
}
async function pollStatus() {
  if(statusBusy)return;statusBusy=true;
  try{
    const s=await request('/api/status');
    $('run-status').textContent=s.running?'РАСЧЁТ':'ПАУЗА';$('run-status').classList.toggle('running',s.running);
    $('backend-status').textContent=s.backend||'CPU';$('backend-status').classList.toggle('gpu',s.backend==='CUDA');
    $('generation').textContent=s.generation.toLocaleString();$('alive').textContent=s.alive.toLocaleString();$('dimensions').textContent=`${s.width.toLocaleString()} × ${s.height.toLocaleString()}`;
    $('actual-tps').textContent=Number(s.actualTps)>0?Number(s.actualTps).toFixed(1):'—';$('model-size').textContent=fmtBytes(s.modelBytesPerCell);$('model-total').textContent=fmtBytes(s.totalModelBytes);$('step-time').textContent=`ШАГ ${s.lastStepMs.toFixed(1)} ms`;$('step-detail').textContent=`${s.lastStepMs.toFixed(2)} ms`;$('worker-count').textContent=s.workers;$('memory-label').textContent=`RAM-модели ${fmtBytes(s.totalModelBytes)}`;
    $('backend-detail').textContent=s.backend||'CPU';$('gpu-device').textContent=s.gpuDevice||'не обнаружен';if($('gpu-vram'))$('gpu-vram').textContent=s.gpuVramTotalBytes?`${fmtBytes(s.gpuVramFreeBytes)} / ${fmtBytes(s.gpuVramTotalBytes)}`:'—';$('gpu-precision').textContent=s.gpuPrecision||'—';
    $('gpu-warning').hidden=!s.gpuReason;$('gpu-warning').textContent=s.gpuReason||'';
    if(![$('tps'),$('tps-drawer')].includes(document.activeElement)){$('tps').value=s.targetTps;$('tps-drawer').value=s.targetTps;$('tps-value').textContent=Number(s.targetTps).toFixed(1);$('tps-drawer-value').textContent=`${Number(s.targetTps).toFixed(1)} gen/s`;}
    if(document.activeElement!==$('workers'))$('workers').value=s.workers;
    if(!document.activeElement.matches('#mutation,#mutation-strength,#survival,#birth,#drain,#recovery')){
      $('mutation').value=s.mutationRate;$('mutation-value').textContent=`${(s.mutationRate*100).toFixed(2)}%`;
      $('mutation-strength').value=s.mutationStrength;$('mutation-strength-value').textContent=Number(s.mutationStrength).toFixed(2);
      $('survival').value=s.survivalThreshold;$('survival-value').textContent=Number(s.survivalThreshold).toFixed(2);
      $('birth').value=s.birthThreshold;$('birth-value').textContent=Number(s.birthThreshold).toFixed(2);
      $('drain').value=s.energyDrain;$('drain-value').textContent=Number(s.energyDrain).toFixed(4);
      $('recovery').value=s.energyRecovery;$('recovery-value').textContent=Number(s.energyRecovery).toFixed(5);
    }
    if(!$('grid-width').dataset.touched)$('grid-width').value=s.width;if(!$('grid-height').dataset.touched)$('grid-height').value=s.height;
  }catch(e){toast(`Статус: ${e.message}`);}finally{statusBusy=false;}
}
async function inspectCell(id){
  try{const c=await request(`/api/cells/${id}`);state.selected=id;$('inspector').hidden=false;document.body.classList.add('inspector-open');
    $('cell-id').textContent=`Клетка #${c.id.toLocaleString()}`;$('cell-coords').textContent=`x ${c.x} · y ${c.y}`;$('cell-state-label').textContent=c.alive?'АКТИВНАЯ':'СПЯЩАЯ';$('cell-state-dot').className=`live-dot ${c.alive?'':'inactive'}`;
    $('cell-age').textContent=c.age.toLocaleString();$('cell-energy').textContent=c.energy.toFixed(4);if($('cell-stamina'))$('cell-stamina').textContent=Number(c.stamina??0).toFixed(4);$('cell-weights-count').textContent=c.weightCount.toLocaleString();$('weight-mean').textContent=c.meanAbsWeight.toFixed(5);$('weight-min').textContent=c.minWeight.toFixed(4);$('weight-max').textContent=c.maxWeight.toFixed(4);if($('cell-memory-size'))$('cell-memory-size').textContent=`Веса len/cap: ${c.weightLen.toLocaleString()}/${c.weightCap.toLocaleString()} · память len/cap: ${c.memoryLen}/${c.memoryCap} · состояния: ${c.stateArrayLen.toLocaleString()}/${c.stateArrayCap.toLocaleString()} · логические веса: ${fmtBytes(c.weightLogicalBytes)} · память: ${fmtBytes(c.memoryLogicalBytes)} · структура Go: ${fmtBytes(c.cellStructBytes)} · CPU-массивы весов: ${fmtBytes(c.cpuBackingArrayBytes)} · массив состояний: ${fmtBytes(c.stateBackingArrayBytes)} · RAM на клетку: ${fmtBytes(c.cpuArrayShareBytes+c.stateLogicalBytes)} · GPU-копия: ${fmtBytes(c.gpuCopyBytes)}`;
    $('memory-values').innerHTML=c.memory.map((v,i)=>`<span title="Memory ${i}">${i}: ${v.toFixed(2)}</span>`).join('');$('weight-values').innerHTML=c.firstWeights.map((v,i)=>`<span title="weight ${i}">${v.toFixed(3)}</span>`).join('');render();
  }catch(e){toast(`Клетка: ${e.message}`);}
}
function pointerToCell(clientX,clientY){const m=viewMetrics();let x=(clientX-$('stage').getBoundingClientRect().left-m.left)/m.width,y=(clientY-$('stage').getBoundingClientRect().top-m.top)/m.height;
  x=(x-0.5-state.panX)*state.zoom+0.5;y=(y-0.5+state.panY)*state.zoom+0.5;
  if(x<0||y<0||x>=1||y>=1)return null;const cx=Math.floor(x*state.width),cy=Math.floor(y*state.height);return cy*state.width+cx;}
canvas.addEventListener('pointerdown',e=>{if(e.button!==0)return;state.dragging=true;state.dragMoved=false;state.lastPointerX=e.clientX;state.lastPointerY=e.clientY;canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener('pointermove',e=>{if(!state.dragging)return;const dx=e.clientX-state.lastPointerX,dy=e.clientY-state.lastPointerY;if(Math.abs(dx)+Math.abs(dy)>2)state.dragMoved=true;if(state.dragMoved){const m=viewMetrics();state.panX+=dx/m.width/state.zoom;state.panY-=dy/m.height/state.zoom;render();}state.lastPointerX=e.clientX;state.lastPointerY=e.clientY;});
canvas.addEventListener('pointerup',e=>{if(!state.dragging)return;state.dragging=false;if(!state.dragMoved){const id=pointerToCell(e.clientX,e.clientY);if(id!==null)inspectCell(id);}});
canvas.addEventListener('pointercancel',()=>state.dragging=false);
canvas.addEventListener('wheel',e=>{e.preventDefault();const old=state.zoom;state.zoom=Math.max(1,Math.min(24,state.zoom*(e.deltaY<0?1.18:1/1.18)));if(state.zoom===1){state.panX=0;state.panY=0;}$('zoom-label').textContent=`${Math.round(state.zoom*100)}%`;render();},{passive:false});
$('zoom-in').onclick=()=>{state.zoom=Math.min(24,state.zoom*1.25);$('zoom-label').textContent=`${Math.round(state.zoom*100)}%`;render();};$('zoom-out').onclick=()=>{state.zoom=Math.max(1,state.zoom/1.25);if(state.zoom===1)state.panX=state.panY=0;$('zoom-label').textContent=`${Math.round(state.zoom*100)}%`;render();};$('fit-view').onclick=()=>{state.zoom=1;state.panX=state.panY=0;$('zoom-label').textContent='100%';render();};

$('start-btn').onclick=async()=>{try{await post('/api/control/start');await pollStatus();}catch(e){toast(e.message);}};
$('pause-btn').onclick=async()=>{try{await post('/api/control/pause');await pollStatus();}catch(e){toast(e.message);}};
$('stop-btn').onclick=async()=>{if(!confirm('Остановить расчёт и сохранить полный checkpoint autosave?'))return;try{await post('/api/control/stop');await pollStatus();toast('Расчёт остановлен · checkpoint сохранён');}catch(e){toast(`Dump: ${e.message}`);}};
$('step-btn').onclick=async()=>{try{await post('/api/control/step');await pollStatus();await pollFrame();}catch(e){toast(e.message);}};

function runtimePayload(){return {targetTps:Number($('tps-drawer').value),workers:Number($('workers').value),mutationRate:Number($('mutation').value),mutationStrength:Number($('mutation-strength').value),survivalThreshold:Number($('survival').value),birthThreshold:Number($('birth').value),energyDrain:Number($('drain').value),energyRecovery:Number($('recovery').value),backendMode:$('backend-mode')?.value||'auto'};}
async function sendRuntime(){try{await post('/api/config',runtimePayload());state.lastRuntimeSend=Date.now();}catch(e){toast(`Параметры: ${e.message}`);}}
function queueRuntime(){clearTimeout(state.runtimeTimer);state.runtimeTimer=setTimeout(sendRuntime,180);}
function syncSpeed(v){$('tps').value=v;$('tps-drawer').value=v;$('tps-value').textContent=Number(v).toFixed(1);$('tps-drawer-value').textContent=`${Number(v).toFixed(1)} gen/s`;queueRuntime();}
$('tps').addEventListener('input',e=>syncSpeed(e.target.value));$('tps-drawer').addEventListener('input',e=>syncSpeed(e.target.value));
$('mutation').addEventListener('input',()=>{$('mutation-value').textContent=`${(Number($('mutation').value)*100).toFixed(2)}%`;queueRuntime();});
$('mutation-strength').addEventListener('input',()=>{$('mutation-strength-value').textContent=Number($('mutation-strength').value).toFixed(2);queueRuntime();});
$('survival').addEventListener('input',()=>{$('survival-value').textContent=Number($('survival').value).toFixed(2);queueRuntime();});
$('birth').addEventListener('input',()=>{$('birth-value').textContent=Number($('birth').value).toFixed(2);queueRuntime();});
$('drain').addEventListener('input',()=>{$('drain-value').textContent=Number($('drain').value).toFixed(4);queueRuntime();});
$('recovery').addEventListener('input',()=>{$('recovery-value').textContent=Number($('recovery').value).toFixed(5);queueRuntime();});
$('apply-runtime').onclick=async()=>{clearTimeout(state.runtimeTimer);await sendRuntime();toast('Параметры применены');await pollStatus();};
$('density').addEventListener('input',()=> $('density-value').textContent=`${Math.round(Number($('density').value)*100)}%`);
for(const id of ['grid-width','grid-height'])$(id).addEventListener('input',()=>$(id).dataset.touched='true');
document.querySelectorAll('[data-grid]').forEach(btn=>btn.onclick=()=>{$('grid-width').value=btn.dataset.grid;$('grid-height').value=btn.dataset.grid;$('grid-width').dataset.touched='true';$('grid-height').dataset.touched='true';});
$('reset-btn').onclick=async()=>{if(!confirm('Создать новое поле? Текущая популяция и её веса будут заменены. Сохрани checkpoint заранее.'))return;try{await post('/api/control/reset',{width:Number($('grid-width').value),height:Number($('grid-height').value),initialDensity:Number($('density').value),seed:Number($('seed').value),initialMode:$('initial-mode')?.value||'uniform'});state.selected=null;$('inspector').hidden=true;document.body.classList.remove('inspector-open');$('grid-width').dataset.touched='';$('grid-height').dataset.touched='';state.zoom=1;state.panX=state.panY=0;toast('Новое поле создано');await pollStatus();await pollFrame();}catch(e){toast(e.message);}};
$('save-btn').onclick=async()=>{const name=prompt('Имя checkpoint (латиница, цифры, - _ .):',`generation-${state.generation}`);if(!name)return;try{const r=await post('/api/checkpoints/save',{name});toast(`Сохранено: ${r.name}`);}catch(e){toast(e.message);}};
$('load-btn').onclick=async()=>{try{const r=await request('/api/checkpoints');if(!r.items.length){toast('Checkpoint-файлов пока нет');return;}const names=r.items.map(x=>x.name);const name=prompt(`Введите имя checkpoint:\n${names.join('\n')}`,names[names.length-1]);if(!name)return;if(!confirm(`Загрузить ${name}? Текущее состояние будет заменено.`))return;await post('/api/checkpoints/load',{name});state.selected=null;$('inspector').hidden=true;document.body.classList.remove('inspector-open');toast('Checkpoint загружен · расчёт остановлен');await pollStatus();await pollFrame();}catch(e){toast(e.message);}};
$('record-btn').onclick=()=>{if(!state.recording){if(!canvas.captureStream||!window.MediaRecorder){toast('Запись видео не поддерживается');return;}const stream=canvas.captureStream(30);let opts={};if(MediaRecorder.isTypeSupported('video/webm;codecs=vp9'))opts.mimeType='video/webm;codecs=vp9';try{state.chunks=[];state.recorder=new MediaRecorder(stream,opts);state.recorder.ondataavailable=e=>{if(e.data.size)state.chunks.push(e.data);};state.recorder.onstop=()=>{const blob=new Blob(state.chunks,{type:state.recorder.mimeType||'video/webm'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`neural-aquarium-${state.generation}.webm`;a.click();URL.revokeObjectURL(url);toast('Видео сохранено');};state.recorder.start();state.recording=true;$('record-btn').textContent='■ Стоп видео';}catch(e){toast(e.message);}}else{state.recorder.stop();state.recording=false;$('record-btn').textContent='● Видео';}};
function toggleDrawer(open){$('settings-drawer').classList.toggle('open',open);$('drawer-backdrop').classList.toggle('open',open);$('settings-drawer').setAttribute('aria-hidden',String(!open));document.body.classList.toggle('settings-open',open);}
$('settings-toggle').onclick=()=>toggleDrawer(true);$('scripts-toggle').onclick=()=>{toggleDrawer(true);setTimeout(()=>$('scripts-section').scrollIntoView({behavior:'smooth',block:'start'}),80)};$('settings-close').onclick=()=>toggleDrawer(false);$('drawer-backdrop').onclick=()=>toggleDrawer(false);
$('close-inspector').onclick=()=>{$('inspector').hidden=true;state.selected=null;document.body.classList.remove('inspector-open');render();};
$('minimize-quickbar').onclick=()=>{state.quickbarCollapsed=!state.quickbarCollapsed;$('quickbar').classList.toggle('collapsed',state.quickbarCollapsed);$('minimize-quickbar').textContent=state.quickbarCollapsed?'+':'−';};
$('hide-ui').onclick=()=>{state.uiHidden=!state.uiHidden;if(state.uiHidden){toggleDrawer(false);$('inspector').hidden=true;document.body.classList.remove('inspector-open');}document.body.classList.toggle('ui-hidden',state.uiHidden);render();};
document.addEventListener('keydown',e=>{if(e.key.toLowerCase()==='f'&&e.target.tagName!=='INPUT'&&e.target.tagName!=='TEXTAREA')$('hide-ui').click();if(e.key==='Escape'){toggleDrawer(false);if(state.uiHidden)$('hide-ui').click();}});
for(const id of ['alive-color','dead-color','energy-color','grid-lines','glow'])$(id).addEventListener('input',render);
window.addEventListener('resize',render);

async function frameLoop(){
  await pollFrame();
  const cells=Math.max(1,state.width*state.height);
  const interval=Math.min(100,Math.max(33,Math.round(33*cells/(512*512))));
  setTimeout(frameLoop,interval);
}
try{if(initGL()){frameLoop();pollStatus();setInterval(pollStatus,1200);}}catch(e){$('canvas-overlay').textContent=`WebGL init error: ${e.message}`;toast(e.message);}

// v0.3 management panels: CRUD is outside the generation hot path.
function speciesPalette(species){const a=[];for(let i=0;i<8;i++){const sp=species.find(x=>x.id===i);const rgb=hexRGB(sp?.color||'#667788');a.push(...rgb)}return a}
let selectedConfigId=null,selectedRuleId=null,selectedRuleVersion=1;
function syncConfigControls(c){const pairs=[['tps','targetTPS'],['tps-drawer','targetTPS'],['mutation','mutationRate'],['mutation-strength','mutationStrength'],['survival','survivalThreshold'],['birth','birthThreshold'],['drain','energyDrain'],['recovery','energyRecovery'],['workers','workers'],['grid-width','width'],['grid-height','height'],['density','initialDensity'],['seed','seed'],['initial-mode','initialMode'],['backend-mode','backendMode']];for(const [id,key] of pairs){const el=$(id);if(el&&c[key]!==undefined)el.value=c[key]}}
async function refreshSavedConfigs(){const r=await request('/api/saved-configs');const sel=$('saved-config-list');if(!sel)return;sel.innerHTML='';for(const x of r.items){const o=document.createElement('option');o.value=x.id;o.textContent=x.name;sel.append(o)}if(selectedConfigId)sel.value=String(selectedConfigId)}
async function refreshRules(){const r=await request('/api/rules');const sel=$('rule-list');if(!sel)return;sel.innerHTML='';for(const x of r.items){const o=document.createElement('option');o.value=x.id;o.textContent=x.name;sel.append(o)}if(selectedRuleId)sel.value=String(selectedRuleId)}
window.addEventListener('DOMContentLoaded',()=>{
 if($('save-config-v3'))$('save-config-v3').onclick=async()=>{try{const cfg=await request('/api/config');const saved=await post('/api/saved-configs',{id:selectedConfigId||0,name:$('config-name').value||`Эксперимент ${new Date().toLocaleString()}`,description:$('config-description').value,config:cfg,activeRuleId:cfg.activeRuleId??null});selectedConfigId=saved.id;await refreshSavedConfigs();toast(`Конфигурация сохранена: ${saved.name}`)}catch(e){toast(e.message)}};
 if($('load-config-v3'))$('load-config-v3').onclick=async()=>{try{selectedConfigId=Number($('saved-config-list').value);const all=await request('/api/saved-configs');const item=all.items.find(x=>x.id===selectedConfigId);if(item){$('config-name').value=item.name;$('config-description').value=item.description}await post(`/api/saved-configs/${selectedConfigId}/load`);const c=await request('/api/config');if($('species-json'))$('species-json').value=JSON.stringify(c.species||[],null,2);state.speciesColors=speciesPalette(c.species||[]);syncConfigControls(c);loadSpeciesEditorV4(c);toast('Конфигурация загружена')}catch(e){toast(e.message)}};
 if($('copy-config-v3'))$('copy-config-v3').onclick=async()=>{try{const all=await request('/api/saved-configs');const item=all.items.find(x=>x.id===Number($('saved-config-list').value));if(!item)throw new Error('Выбери конфигурацию');await post(`/api/saved-configs/${item.id}/load`);$('config-name').value=item.name+' — копия';$('config-description').value=item.description;selectedConfigId=null;toast('Копия готова к сохранению')}catch(e){toast(e.message)}};
 if($('delete-config-v3'))$('delete-config-v3').onclick=async()=>{try{await request(`/api/saved-configs/${$('saved-config-list').value}`,{method:'DELETE'});if(selectedConfigId===Number($('saved-config-list').value))selectedConfigId=null;await refreshSavedConfigs();toast('Конфигурация удалена')}catch(e){toast(e.message)}};
 if($('save-rule-v3'))$('save-rule-v3').onclick=async()=>{try{const x=await post('/api/rules',{id:selectedRuleId||0,name:$('rule-name').value,description:$('rule-description').value,code:$('rule-code').value,version:selectedRuleId?selectedRuleVersion+1:1});selectedRuleId=x.id;selectedRuleVersion=x.version;await refreshRules();toast(`Правило сохранено: ${x.name}`)}catch(e){toast(e.message)}};
 if($('activate-rule-v3'))$('activate-rule-v3').onclick=async()=>{try{const r=await request('/api/rules');const x=r.items.find(v=>String(v.id)===$('rule-list').value);if(!x)throw new Error('Выбери правило');await post('/api/rules/activate',{code:x.code,enabled:true,ruleId:x.id,ruleVersion:x.version});toast('Правило активно')}catch(e){toast(e.message)}};
 if($('edit-rule-v3'))$('edit-rule-v3').onclick=async()=>{try{const r=await request('/api/rules');const x=r.items.find(v=>String(v.id)===$('rule-list').value);if(!x)throw new Error('Выбери правило');selectedRuleId=x.id;selectedRuleVersion=x.version;$('rule-name').value=x.name;$('rule-description').value=x.description;$('rule-code').value=x.code;toast('Правило загружено в редактор')}catch(e){toast(e.message)}};if($('delete-rule-v3'))$('delete-rule-v3').onclick=async()=>{try{await request(`/api/rules/${$('rule-list').value}`,{method:'DELETE'});selectedRuleId=null;await refreshRules();toast('Правило удалено')}catch(e){toast(e.message)}};
 if($('disable-rule-v3'))$('disable-rule-v3').onclick=async()=>{try{await post('/api/rules/activate',{code:'',enabled:false});toast('Пользовательские правила отключены')}catch(e){toast(e.message)}};
 refreshSavedConfigs().catch(()=>{});refreshRules().catch(()=>{});request('/api/config').then(c=>{if($('species-json'))$('species-json').value=JSON.stringify(c.species||[],null,2);state.speciesColors=speciesPalette(c.species||[]);syncConfigControls(c)}).catch(()=>{});setInterval(async()=>{try{const r=await request('/api/species');if($('species-counts'))$('species-counts').textContent='Численность видов: '+r.species.map(x=>`${x.name}: ${r.counts[x.id]||0}`).join(' · ');const legend=$('species-legend');if(legend){legend.replaceChildren();for(const sp of r.species){const item=document.createElement('span');item.style.color=sp.color;item.style.marginRight='12px';item.textContent=`● ${sp.name}: ${(r.counts[sp.id]||0).toLocaleString()}`;legend.append(item)}}}catch{}},5000);
});

// v0.4: schema-driven species editor. Editing is outside the simulation hot loop.
const speciesFieldsV4 = [
  ['name','Название','text'],['description','Описание','text'],['color','Цвет','color'],
  ['initialPercent','Начальная доля, %','number'],['maxPopulationPercent','Лимит популяции, % (0=без лимита)','number'],
  ['energyGain','Бонус энергии при охоте','number'],['maxEnergy','Максимум энергии','number'],
  ['stamina','Максимальная выносливость','number'],['staminaDrain','Расход выносливости за поколение','number'],['staminaRecovery','Восстановление выносливости','number'],['huntStaminaCost','Выносливость на охоту','number'],['reproductionStaminaCost','Выносливость на размножение','number'],
  ['reproductionCost','Стоимость размножения','number'],['mutationRate','Частота мутаций','number'],['mutationStrength','Сила мутаций','number'],
  ['energyDrain','Расход энергии','number'],['energyRecovery','Восстановление энергии','number'],
  ['canReproduce','Размножение','checkbox'],['canConsume','Охота','checkbox'],
  ['huntGain','Энергия за добычу','number'],['huntDamage','Сила охоты','number'],['protection','Защита от охоты','number']
];
let speciesDraftV4 = [], traitDraftV4 = [];
function v4Field(label,key,value,type='number'){
  const wrap=document.createElement('label');wrap.className='field-label';wrap.textContent=label;
  const input=document.createElement('input');input.dataset.key=key;input.type=type;
  if(type==='checkbox')input.checked=!!value;else input.value=value??'';
  wrap.append(input);return wrap;
}
function renderSpeciesV4(){
  const root=$('species-editor');if(!root)return;root.replaceChildren();
  for(const sp of speciesDraftV4){
    const card=document.createElement('details');card.className='species-card';card.open=true;
    const summary=document.createElement('summary');summary.textContent=`${sp.name||'Новый вид'} · ID ${sp.id}`;card.append(summary);
    const grid=document.createElement('div');grid.className='species-fields';
    for(const [key,label,type] of speciesFieldsV4)grid.append(v4Field(label,key,sp[key],type));
    const food=document.createElement('div');food.className='food-mask-editor';const foodTitle=document.createElement('strong');foodTitle.textContent='Питание: какие виды можно поглощать';food.append(foodTitle);
    for(const prey of speciesDraftV4){const lab=document.createElement('label');lab.className='check-label';const cb=document.createElement('input');cb.type='checkbox';cb.dataset.foodId=prey.id;cb.checked=!!(Number(sp.foodMask||0)&(1<<prey.id));lab.append(cb,document.createTextNode(prey.name||`Вид ${prey.id}`));food.append(lab)}grid.append(food);
    for(const td of traitDraftV4){grid.append(v4Field(`Характеристика: ${td.name}`,`trait:${td.key}`,sp.traits?.[td.key]??td.default,'number'))}
    card.append(grid);
    const del=document.createElement('button');del.className='action danger';del.textContent='Удалить вид';del.onclick=()=>{speciesDraftV4=collectSpeciesV4().filter(x=>x.id!==sp.id);renderSpeciesV4()};card.append(del);
    root.append(card);
  }
  const traits=$('trait-definitions');if(traits){traits.replaceChildren();for(const td of traitDraftV4){const row=document.createElement('div');row.className='system-line';const label=document.createElement('span');label.textContent=`${td.name} (${td.key}) · ${td.min}…${td.max}`;const del=document.createElement('button');del.className='tiny-icon';del.textContent='×';del.onclick=()=>{traitDraftV4=traitDraftV4.filter(x=>x.key!==td.key);for(const sp of speciesDraftV4)delete sp.traits?.[td.key];renderSpeciesV4()};row.append(label,del);traits.append(row)}}
}
function collectSpeciesV4(){
  const cards=[...$('species-editor').querySelectorAll('.species-card')];
  return cards.map((card,i)=>{const old=speciesDraftV4[i];const sp={...old,traits:{...(old.traits||{})}};for(const input of card.querySelectorAll('input[data-key]')){const key=input.dataset.key;const val=input.type==='checkbox'?input.checked:input.type==='number'?Number(input.value):input.value;if(key.startsWith('trait:'))sp.traits[key.slice(6)]=val;else sp[key]=val;}let mask=0;for(const cb of card.querySelectorAll('input[data-food-id]'))if(cb.checked)mask|=(1<<Number(cb.dataset.foodId));sp.foodMask=mask;return sp;});
}
function loadSpeciesEditorV4(cfg){speciesDraftV4=(cfg.species||[]).map(x=>({...x,traits:{...(x.traits||{})}}));traitDraftV4=(cfg.traitDefinitions||[]).map(x=>({...x}));renderSpeciesV4();}
function addSpeciesV4(){speciesDraftV4=collectSpeciesV4();if(speciesDraftV4.length>=8){toast('Поддерживается максимум 8 видов');return}const used=new Set(speciesDraftV4.map(x=>x.id));let id=0;while(used.has(id))id++;speciesDraftV4.push({id,name:`Вид ${id}`,description:'Пользовательский вид',color:'#d4a5ff',canReproduce:true,canConsume:false,foodMask:0,energyGain:0.2,initialPercent:0,maxPopulationPercent:25,maxEnergy:1,stamina:1,staminaDrain:0.001,reproductionCost:0.08,mutationRate:0.001,mutationStrength:0.1,energyDrain:0.001,energyRecovery:0.0002,huntGain:0.2,huntDamage:0.2,protection:0.05,traits:{}});renderSpeciesV4()}
async function applySpeciesV4(){const species=collectSpeciesV4();const total=species.reduce((a,x)=>a+Number(x.initialPercent||0),0);if(total>100.001)throw new Error('Сумма начального распределения видов не должна превышать 100%');await post('/api/config',{species,traitDefinitions:traitDraftV4});speciesDraftV4=species;state.speciesColors=speciesPalette(species);$('species-json').value=JSON.stringify(species,null,2);toast('Характеристики видов применены без перезапуска');}
window.addEventListener('DOMContentLoaded',()=>{
  const originalLoad=request('/api/config').then(loadSpeciesEditorV4).catch(()=>{});
  $('add-species-v4')?.addEventListener('click',addSpeciesV4);
  $('add-trait-v4')?.addEventListener('click',()=>{speciesDraftV4=collectSpeciesV4();const key=$('trait-key').value.trim(),name=$('trait-name').value.trim();if(!/^[a-zA-Z][a-zA-Z0-9_]{0,47}$/.test(key)||!name){toast('Укажи название и ключ характеристики (латиница)');return}if(traitDraftV4.some(x=>x.key===key)){toast('Такая характеристика уже существует');return}const td={key,name,description:$('trait-description').value,min:Number($('trait-min').value),max:Number($('trait-max').value),default:0};if(td.min>td.max){toast('Минимум больше максимума');return}traitDraftV4.push(td);for(const sp of speciesDraftV4){sp.traits??={};sp.traits[key]=td.default}renderSpeciesV4();});
  $('apply-species-v3')?.addEventListener('click',()=>applySpeciesV4().catch(e=>toast(e.message)));
  setInterval(async()=>{try{const r=await request('/api/species');const stats=r.statistics||[];const root=$('species-statistics');if(root){root.replaceChildren();for(const x of stats){const row=document.createElement('div');row.className='species-stat-row';row.textContent=`${x.name}: ${x.count.toLocaleString()} (${x.populationPercent.toFixed(1)}%) · рожд. ${x.births} · смерт. ${x.deaths} · съедено ${x.eaten} · ср. энергия ${x.averageEnergy.toFixed(3)}`;root.append(row)}}}catch{}},4000);
});
