const startup=require("fs");startup.writeFileSync(process.argv[3],"");
const fs=require("fs"),path=require("path");
const groups=[];
const source=process.argv[2];
for(const line of fs.readFileSync(source,"utf8").trim().split(/\r?\n/).slice(1)){
 const [,n,,x,y,t]=line.split(",").map(Number);
 (groups[n]??=[]).push(x,y,t);
}
const {sin,cos,abs,sign,max,min,sqrt}=Math;
function center(p){
 let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity;
 for(let i=0;i<p.length;i+=3){
  const r=(abs(cos(p[i+2]))+abs(sin(p[i+2])))/2;
  left=min(left,p[i]-r);right=max(right,p[i]+r);
  bottom=min(bottom,p[i+1]-r);top=max(top,p[i+1]+r);
 }
 for(let i=0;i<p.length;i+=3){
  p[i]-=(left+right)/2;p[i+1]-=(bottom+top)/2;
 }
 return max(right-left,top-bottom);
}
function relax(p,L,iterations){
 const n=p.length,force=new Float64Array(n),vel=new Float64Array(n);
 const C=new Float64Array(n),S=new Float64Array(n),a=new Int32Array(8*n),b=new Int32Array(8*n);
 const next=new Int32Array(n),head=new Int32Array(4096);
 let count=0,energy=0,worst=0,dt=.16,alpha=.12,positive=0;
 for(let it=0;it<iterations;it++){
  if(it%16===0){
   count=0;head.fill(-1);
   for(let i=0;i<n;i+=3){
    const key=Math.floor(32+p[i]/1.6)*64+Math.floor(32+p[i+1]/1.6);
    for(let u=key-64;u<=key+64;u+=64)for(let k=u-1;k<=u+1;k++){
     for(let j=head[k];j>=0;j=next[j]){
      const dx=p[i]-p[j],dy=p[i+1]-p[j+1];
      if(dx*dx+dy*dy<2.55){a[count]=i;b[count++]=j;}
     }
    }
    next[i]=head[key];head[key]=i;
   }
  }
  energy=0;worst=0;
  const eps=.00015*(1-it/iterations)**2+.00000015;
  const grad=x=>x/max(eps,abs(x));
  for(let i=0;i<n;i+=3){
   const c=C[i]=cos(p[i+2]),s=S[i]=sin(p[i+2]),h=.5*(abs(c)+abs(s)-L);
   const x=max(0,abs(p[i])+h),y=max(0,abs(p[i+1])+h);
   force[i]=-sign(p[i])*x;force[i+1]=-sign(p[i+1])*y;
   force[i+2]=(x+y)*.5*(grad(c)*s-grad(s)*c);
   energy+=x*x+y*y;worst=max(worst,x,y);
  }
  for(let k=0;k<count;k++){
   const i=a[k],j=b[k],dx=p[i]-p[j],dy=p[i+1]-p[j+1];
   if(dx*dx+dy*dy>2.0000001)continue;
   const ci=C[i],si=S[i],cj=C[j],sj=S[j];
   const co=ci*cj+si*sj,so=si*cj-ci*sj,r=(1+abs(co)+abs(so))*.5;
   const u=dx*ci+dy*si,v=dy*ci-dx*si,w=dx*cj+dy*sj,z=dy*cj-dx*sj;
   const m=max(abs(u),abs(v),abs(w),abs(z));
   if(m>=r)continue;
   const delta=r-m;
   energy+=delta*delta;worst=max(worst,delta);
   let nx,ny,owner=i;
   if(abs(u)===m){nx=ci*sign(u);ny=si*sign(u);}
   else if(abs(v)===m){nx=-si*sign(v);ny=ci*sign(v);}
   else if(abs(w)===m){owner=j;nx=cj*sign(w);ny=sj*sign(w);}
   else{owner=j;nx=-sj*sign(z);ny=cj*sign(z);}
   const torque=.5*(grad(so)*co-grad(co)*so)*delta;
   force[i]+=nx*delta;force[i+1]+=ny*delta;force[i+2]-=torque;
   force[j]-=nx*delta;force[j+1]-=ny*delta;force[j+2]+=torque;
   force[owner+2]+=(dy*nx-dx*ny)*delta;
  }
  let power=0,f2=0,v2=0;
  for(let i=0;i<n;i++){power+=vel[i]*force[i];v2+=vel[i]**2;f2+=force[i]**2;}
  if(power<=0){vel.fill(0);positive=0;dt=max(.025,dt*.55);alpha=.15;}
  else if(++positive>6){dt=min(.38,dt*1.075);alpha*=.987;}
  const scale=power>0?alpha*sqrt(v2/(f2+1e-40)):0;
  for(let i=0;i<n;i++){
   vel[i]=(1-alpha)*vel[i]+(scale+dt)*force[i];
   p[i]+=min(.003,max(-.003,dt*vel[i]));
  }
 }
 return [energy,worst];
}




let candidates=[];
const tfile=path.join(__dirname,"cpu_targets.json");
if(fs.existsSync(tfile)){
 try{
  const loaded=JSON.parse(fs.readFileSync(tfile,"utf8"));
  if(Array.isArray(loaded)&&loaded.length>0)candidates=loaded.filter(([n])=>groups[n]);
 }catch(e){}
}
if(!candidates.length){
 for(let n=105;n<=1000;n++){
  const p=groups[n],L=center(p);
  let tilt=0;
  for(let i=2;i<p.length;i+=3)if(abs(sin(2*p[i]))>.02)tilt++;
  if(tilt<7||L%1>.998||abs(L%1-.70710678)<1e-5)continue;
  candidates.push([n,n>=700?5:(n>=500?3:(n>=350?1.5:1))]);
 }
}
let state=Number(process.argv[4]);
function random(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;}
const keyed=candidates.map(([n,w])=>[n,-Math.log(Math.max(1e-12,random()))/w]);
keyed.sort((a,b)=>a[1]-b[1]);
const targets=keyed.slice(0,Number(process.argv[5])).map(x=>x[0]);
const deltas=[.0018,.0034,.0044,.0075];
const workerDelta=deltas[Math.abs(Number(process.argv[4]))%deltas.length];
const out=process.argv[3];
const current=new Map();
const depth=Number(process.argv[6]);
for(let round=0;round<depth;round++){
 for(const n of targets){if(fs.existsSync("STOP.txt"))break;
  const L=center(groups[n]),delta=workerDelta;
  if(!current.has(n)){
   const seed=Float64Array.from(groups[n]);
   const [e]=relax(seed,L-delta,2300);
   current.set(n,{e0:e,best:e,p:seed,champ:seed,energy:e});
  }
  const item=current.get(n);
  const p=Float64Array.from(round%5===0?item.champ:item.p);
  let k=0,peak=-1;
  for(let i=0;i<p.length;i+=3){
   const change=abs(p[i+2]-groups[n][i+2])+.001;
   const score=(round%3===0?change:1)*random();
   if(score>peak){peak=score;k=i;}
  }
  const x=p[k],y=p[k+1],dx=random()-.5,dy=random()-.5,da=random()-.5;
  const scale=.012+.29*random()**2;
  for(let i=0;i<p.length;i+=3){
   const r2=(p[i]-x)**2+(p[i+1]-y)**2;
   const w=scale*Math.exp(-r2/(round%2?14:3));
   p[i]+=(dx+.4*(random()-.5))*w;
   p[i+1]+=(dy+.4*(random()-.5))*w;
   p[i+2]+=(da+random()-.5)*w;
  }
  relax(p,L-.01-.031*random(),400);
  const [e,worst]=relax(p,L-delta,1850);
  if(e<item.energy || random()<Math.exp((item.energy-e)/(.06*item.e0))){
   item.energy=e;item.p=p;
  }
  if(e<item.best){
   if(e<item.best*.98||e<item.e0*.75){
    fs.appendFileSync(out,JSON.stringify({n,round,cost:e/item.e0,energy:e,worst,delta,p:Array.from(p)})+'\n');
   }
   item.best=e;item.champ=p;
  }
 }
 console.log('round',round,...[...current].map(([n,r])=>[n,r.best/r.e0]).sort((a,b)=>a[1]-b[1]).slice(0,3));
}





