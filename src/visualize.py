"""Local movement views; no original videos required."""
import json

import numpy as np

from src.preprocess import prepare_arm


def skeleton_html(frame, config) -> str:
    stride = max(1, int(round(config["preprocessing"]["fps"] / 12)))
    data = {side: prepare_arm(frame, side, config).points[::stride] for side in ("left", "right")}
    arrays = np.concatenate(list(data.values()), axis=1)
    finite = arrays.reshape(-1, 2)
    finite = finite[np.isfinite(finite).all(axis=1)]
    if not len(finite):
        return "<p>No reliable landmarks to display.</p>"
    low, high = finite.min(axis=0), finite.max(axis=0)
    payload = {side: np.where(np.isfinite(points), points, None).tolist() for side, points in data.items()}
    payload["bounds"] = [low.tolist(), high.tolist()]
    payload["fps"] = config["preprocessing"]["fps"] / stride
    encoded = json.dumps(payload, allow_nan=False)
    return """<!doctype html><html><head><style>
body{margin:0;font:14px system-ui;color:#e6edf3;background:#101923}
canvas{width:100%;height:310px;background:#101923;border-radius:12px}
.bar{display:flex;align-items:center;gap:12px;padding:10px}input{flex:1;accent-color:#50dbc1}
button{background:#50dbc1;color:#10212b;border:0;border-radius:6px;padding:8px 16px;cursor:pointer}
</style></head><body><canvas id="scene" width="900" height="390"></canvas>
<div class="bar"><button id="play">Play</button><input aria-label="Movement frame" id="frame" type="range" min="0" value="0"><span id="time"></span></div>
<script>const data=PAYLOAD;
const canvas=document.getElementById('scene'),ctx=canvas.getContext('2d');
const slider=document.getElementById('frame'),button=document.getElementById('play');
slider.max=data.left.length-1;let playing=false,index=0;
const low=data.bounds[0],high=data.bounds[1];
const scale=Math.min(780/Math.max(1,high[0]-low[0]),290/Math.max(1,high[1]-low[1]));
const center=[(low[0]+high[0])/2,(low[1]+high[1])/2];
function valid(p){return p&&p.every(x=>x!==null&&Number.isFinite(x));}
function xy(p){return [450+(p[0]-center[0])*scale,195+(p[1]-center[1])*scale];}
function draw(){ctx.clearRect(0,0,900,390);ctx.fillStyle='#101923';ctx.fillRect(0,0,900,390);
[['left','#8db8ff'],['right','#50dbc1']].forEach(([side,color])=>{
const pts=data[side][index];ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=5;
for(let j=0;j<2;j++){if(valid(pts[j])&&valid(pts[j+1])){const a=xy(pts[j]),b=xy(pts[j+1]);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}}
pts.forEach(p=>{if(valid(p)){ctx.beginPath();ctx.arc(...xy(p),7,0,2*Math.PI);ctx.fill();}});
ctx.font='16px system-ui';ctx.fillText(side==='left'?'Left arm':'Right arm',side==='left'?22:140,30);});
slider.value=index;document.getElementById('time').textContent=(index/data.fps).toFixed(1)+' s';}
button.onclick=()=>{playing=!playing;button.textContent=playing?'Pause':'Play';};
slider.oninput=()=>{index=Number(slider.value);draw();};
setInterval(()=>{if(playing){index=(index+1)%data.left.length;draw();}},1000/data.fps);draw();
</script></body></html>""".replace("PAYLOAD", encoded)
