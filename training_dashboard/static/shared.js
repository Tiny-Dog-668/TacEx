"use strict";
let token = "";
const escapeHTML = (v) => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const number = (n) => Number(n || 0).toLocaleString("zh-CN");
const duration = (v) => {if(v == null || !Number.isFinite(v)) return "待估计"; const m = Math.floor(v/60), h = Math.floor(m/60); return h ? `${h} 小时 ${m%60} 分` : m ? `${m} 分 ${Math.floor(v%60)} 秒` : `${Math.floor(v)} 秒`;};
function toast(text) {document.querySelector("#toast").textContent=text;document.querySelector("#toast").hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>document.querySelector("#toast").hidden=true,4500);}
async function api(path, method="GET", data) {const options={method,headers:{}};if(method!=="GET"){options.headers={"Content-Type":"application/json","X-Dashboard-Token":token};options.body=JSON.stringify(data||{});}const r=await fetch(path,options);const result=await r.json();if(!r.ok)throw Error(result.error||"请求失败");return result;}
document.querySelectorAll(".sidebar .nav").forEach(link => link.addEventListener("click", () => {
  document.querySelectorAll(".sidebar .nav").forEach(item => item.classList.toggle("active", item === link));
}));
