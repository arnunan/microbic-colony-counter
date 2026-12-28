// Нейросеть в отдельном потоке: вход RGBA 1280x1280, выход рамки колоний. Фото никуда не отправляются.
"use strict";
const N=1280,CACHE="colony-model-2";let ready=null;
try{caches.delete("colony-model-1")}catch{} // прежняя модель больше не нужна
async function get(name,size,part){ // большие файлы скачиваются один раз и хранятся в браузере
  let c=null;try{c=await caches.open(CACHE);const h=await c.match(name);if(h)return new Uint8Array(await h.arrayBuffer())}catch{}
  const r=await fetch(name);if(!r.ok)throw Error(name+": "+r.status);
  const rd=r.body.getReader(),a=[];let n=0;for(;;){const{done,value}=await rd.read();if(done)break;a.push(value);n+=value.length;part(Math.min(1,n/size))}
  const u=new Uint8Array(n);let o=0;for(const v of a){u.set(v,o);o+=v.length}
  try{if(c)await c.put(name,new Response(u))}catch{}return u;
}
async function load(){
  importScripts("ort.wasm.min.js");let a=0,b=0;const tell=()=>postMessage({load:(a+b)/2});
  const[m,w]=await Promise.all([get("colony.onnx",10497090,v=>{a=v;tell()}),get("ort-wasm-simd-threaded.wasm",11246032,v=>{b=v;tell()})]);
  ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL("./",location.href).href;ort.env.wasm.wasmBinary=w;
  return ort.InferenceSession.create(m,{executionProviders:["wasm"]});
}
function nms(b,lim){ // из сильно перекрытых рамок остаётся самая уверенная
  b.sort((p,q)=>q.p-p.p);const out=[],g=new Map();
  for(const q of b){const X=q.x/40|0,Y=q.y/40|0;let ok=true;
    for(let j=-3;j<=3&&ok;j++)for(let i=-3;i<=3&&ok;i++)for(const o of g.get((Y+j)*999+X+i)||[]){const w=Math.min(q.x+q.w/2,o.x+o.w/2)-Math.max(q.x-q.w/2,o.x-o.w/2),h=Math.min(q.y+q.h/2,o.y+o.h/2)-Math.max(q.y-q.h/2,o.y-o.h/2);if(w>0&&h>0&&w*h/(q.w*q.h+o.w*o.h-w*h)>lim){ok=false;break}}
    if(ok){out.push(q);const k=Y*999+X;g.has(k)?g.get(k).push(q):g.set(k,[q])}}
  return out;
}
let chain=Promise.resolve();
onmessage=e=>{const{id,buf}=e.data;chain=chain.then(async()=>{try{
  const s=await(ready||=load());postMessage({load:1});
  const d=new Uint8ClampedArray(buf),M=N*N,f=new Float32Array(3*M);for(let i=0;i<M;i++){f[i]=d[i*4]/255;f[M+i]=d[i*4+1]/255;f[2*M+i]=d[i*4+2]/255}
  const t=(await s.run({[s.inputNames[0]]:new ort.Tensor("float32",f,[1,3,N,N])}))[s.outputNames[0]],n=t.dims[2],a=t.data,b=[];
  for(let i=0;i<n;i++)if(a[4*n+i]>=.1)b.push({x:a[i],y:a[n+i],w:a[2*n+i],h:a[3*n+i],p:a[4*n+i]});
  postMessage({id,det:nms(b,.6)})}catch(x){ready=null;postMessage({id,err:String(x&&x.message||x)})}})};
