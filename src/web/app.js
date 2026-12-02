"use strict";
const $ = id => document.getElementById(id);
let current = null;
let busy = false;
const canvas = $("drawing"), ctx = canvas.getContext("2d");
function clearCanvas(){ctx.fillStyle="#fff";ctx.fillRect(0,0,canvas.width,canvas.height);}
clearCanvas();
let drawing=false;
const point=e=>{const r=canvas.getBoundingClientRect();return[(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];};
canvas.addEventListener("pointerdown",e=>{drawing=true;canvas.setPointerCapture(e.pointerId);ctx.beginPath();ctx.moveTo(...point(e));});
canvas.addEventListener("pointermove",e=>{if(!drawing)return;ctx.lineWidth=9;ctx.strokeStyle="#27382e";ctx.lineCap="round";ctx.lineJoin="round";ctx.lineTo(...point(e));ctx.stroke();});
canvas.addEventListener("pointerup",()=>drawing=false);
canvas.addEventListener("pointercancel",()=>drawing=false);
$("clear").onclick=clearCanvas;
function status(text,error=false){$("status").textContent=text;$("status").style.color=error?"#b42318":"";}
function setBusy(value){busy=value;for(const id of ["examples","classify-drawing","files"])$(id).disabled=value;}
function asDataURL(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error("Không đọc được ảnh."));reader.readAsDataURL(file);});}
function render(data,inputs){
 current=data;$("total").textContent=data.total;
 for(const key of ["circle","square","triangle","star"])$("count-"+key).textContent=data.counts[key];
 $("count-review").textContent=data.review;$("export").disabled=false;
 const cards=$("cards");cards.replaceChildren();
 for(let i=0;i<data.items.length;i++){
  const item=data.items[i],card=document.createElement("article");card.className="card"+(item.accepted?"":" review-card");
  const imageBox=document.createElement("div");imageBox.className="card-image";
  const img=document.createElement("img");img.src=inputs[i].data;img.alt=inputs[i].name;imageBox.append(img);card.append(imageBox);
  const body=document.createElement("div");body.className="card-body";
  const h=document.createElement("h3");h.textContent=item.name;body.append(h);
  const fn=document.createElement("div");fn.className="file-name";fn.textContent=item.file;body.append(fn);
  const conf=document.createElement("div");conf.className="confidence";const a=document.createElement("span");a.textContent="Độ tin cậy";const b=document.createElement("span");b.textContent=(item.confidence*100).toFixed(1)+"%";conf.append(a,b);body.append(conf);
  const bar=document.createElement("div");bar.className="bar";const fill=document.createElement("i");fill.style.width=(item.confidence*100)+"%";bar.append(fill);body.append(bar);
  const label=document.createElement("span");label.className="state";label.textContent=item.accepted?"ĐÃ TÍNH VÀO TỔNG":"CẦN KIỂM TRA";body.append(label);card.append(body);cards.append(card);
 }
 status("Đã phân loại "+data.total+" ảnh · "+data.review+" ảnh cần kiểm tra.");
}
async function classify(inputs){
 if(busy)return;setBusy(true);status("Đang đọc hình và tổng hợp số lượng…");
 try{
  if(inputs.length<1||inputs.length>24)throw new Error("Hãy chọn từ 1 đến 24 ảnh.");
  const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({images:inputs})});
  const data=await response.json();if(!response.ok)throw new Error(data.error||"Không phân loại được ảnh.");
  render(data,inputs);
 }catch(error){status(error.message,true);}finally{setBusy(false);}
}
async function upload(files){
 try{const list=Array.from(files);if(list.length<1||list.length>24)throw new Error("Hãy chọn từ 1 đến 24 ảnh.");for(const file of list)if(file.size>5000000)throw new Error("Mỗi ảnh tối đa 5 MB.");const inputs=await Promise.all(list.map(async f=>({name:f.name,data:await asDataURL(f)})));await classify(inputs);}catch(error){status(error.message,true);}
}
$("files").onchange=e=>upload(e.target.files);
const drop=$("dropzone");
drop.addEventListener("dragover",e=>{e.preventDefault();drop.classList.add("drag");});
drop.addEventListener("dragleave",()=>drop.classList.remove("drag"));
drop.addEventListener("drop",e=>{e.preventDefault();drop.classList.remove("drag");upload(e.dataTransfer.files);});
$("classify-drawing").onclick=()=>classify([{name:"net-ve-cua-ban.png",data:canvas.toDataURL("image/png")}]);
$("examples").onclick=async()=>{
 if(busy)return;
 try{status("Đang chuẩn bị bộ ảnh minh họa…");const entries=await(await fetch("/api/demo")).json();const inputs=await Promise.all(entries.map(async r=>({name:r.name,data:await asDataURL(await(await fetch(r.url)).blob())})));await classify(inputs);}catch(error){status(error.message,true);}
};
$("export").onclick=()=>{
 if(!current)return;
 const cell=value=>'"'+String(value).replaceAll('"','""')+'"';
 const rows=[["file","class","confidence","accepted","threshold"],...current.items.map(r=>[r.file,r.class,r.confidence,r.accepted,current.threshold])];
 const url=URL.createObjectURL(new Blob(["\ufeff"+rows.map(r=>r.map(cell).join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"}));
 const a=document.createElement("a");a.href=url;a.download="shapesort-results.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
fetch("/api/health").then(r=>r.json()).then(d=>$("policy").textContent="Tự đếm khi độ tin cậy ≥ "+Math.round(d.threshold*100)+"%").catch(()=>status("Không kết nối được model.",true));
