// Draws one plate (one camera view at one moment) of a compiled job with three.js, then finishes the picture.
import * as THREE from 'three';

const DEG = Math.PI / 180;
const lin = (h) => new THREE.Color(h);
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); // as written, not made linear

const QUAD = `varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.,1.); }`;

const DEPTH = `
varying vec2 vUv; uniform sampler2D tC, tD, tO; uniform vec2 px; uniform float near, far, tanF, aspect, focus, blur, ao;
float lz(vec2 u){ float d=texture2D(tD,u).x; return near*far/(far-d*(far-near)); }
vec3 vp(vec2 u){ float z=lz(u); return vec3((u*2.-1.)*vec2(tanF*aspect,tanF)*z,z); }
float coc(float z){ return clamp(abs(z-focus)/z*blur,0.,1.); }`;

// contact shade: how closed-in each point is, drawn at half size with a 4 x 4 pattern that the lens pass averages away
const SHADE = DEPTH + `
void main(){ float z=lz(vUv); if(z>170.){ gl_FragColor=vec4(0.); return; }
  vec3 p=vp(vUv); vec3 l=p-vp(vUv-vec2(px.x,0.)), r=vp(vUv+vec2(px.x,0.))-p, d=p-vp(vUv-vec2(0.,px.y)), u=vp(vUv+vec2(0.,px.y))-p;
  vec3 dx=abs(l.z)<abs(r.z)?l:r, dy=abs(d.z)<abs(u.z)?d:u; vec3 n=normalize(cross(dx,dy)); if(n.z>0.) n=-n;
  float R=clamp(.05*z,.12,1.6), rp=R/(z*tanF)*.5, o=0.; vec2 c=mod(floor(gl_FragCoord.xy),4.); float k=(c.x+4.*c.y)/16.;
  for(int i=0;i<12;i++){ float a=(float(i)+k)*2.39996+k*6.283, s=(float(i)+.3+.7*k)/12.; vec2 q=vUv+vec2(cos(a)/aspect,sin(a))*rp*s;
    vec3 v=vp(q)-p; float m=length(v); o+=max(0.,dot(v/(m+1e-4),n)-.12)*smoothstep(R*1.6,R*.5,m); }
  gl_FragColor=vec4(clamp(o/12.*1.9,0.,.62)*smoothstep(170.,60.,z)); }`;

// lens: contact shade, then a round-aperture blur that grows away from the focus distance
const LENS = DEPTH + `
vec3 shot(vec2 u){ float o=0.; for(int x=0;x<2;x++) for(int y=0;y<2;y++) o+=texture2D(tO,u+(vec2(float(x),float(y))*4.-2.)*px).r; return texture2D(tC,u).rgb*(1.-o*.25*ao); }
void main(){
  float z=lz(vUv); vec3 c=shot(vUv);
  if(blur>.001){
    float me=coc(z); vec3 s=c; float w=1., a=0.;
    for(int i=1;i<56;i++){ float r=sqrt(float(i)/56.); a+=2.39996; vec2 u=vUv+vec2(cos(a),sin(a))*r*17.*px;
      float q=lz(u), k=coc(q); if(q>z) k=min(k,me); float m=smoothstep(r-.09,r+.09,k); s+=shot(u)*m; w+=m; }
    c=s/w; }
  gl_FragColor=vec4(c,1.);
}`;

// drawn lines: on a flat face 1/depth runs straight across the picture, so any bend in it is a crease or an outline
const LINES = DEPTH + `
float iz(vec2 u){ return (1.-texture2D(tD,u).x*(far-near)/far)/near; }
float bend(vec2 u){ float i=max(iz(u),1e-6), e=0.; for(int k=0;k<2;k++){ float w=k==0?1.1:2.0; vec2 a=vec2(px.x*w,0.), b=vec2(0.,px.y*w);
    float h=max(abs(iz(u-a)+iz(u+a)-2.*i),abs(iz(u-b)+iz(u+b)-2.*i))/i; e=max(e,smoothstep(.010,.030,h)); } return e; }
void main(){ vec4 q=texture2D(tC,vUv); vec3 c=q.rgb; float z=1./max(iz(vUv),1e-6); vec2 j=px*.55;
  float e=.28*bend(vUv)+.18*(bend(vUv+vec2(j.x,j.y))+bend(vUv+vec2(-j.x,j.y))+bend(vUv+vec2(j.x,-j.y))+bend(vUv-j));
  e*=smoothstep(80.,8.,z)*.38*smoothstep(0.,.9,q.a); // no lines where a flame covers the world
  gl_FragColor=vec4(mix(c,vec3(.011,.007,.018),e),1.); }`;

const BRIGHT = `varying vec2 vUv; uniform sampler2D tC; uniform vec2 px; void main(){ vec3 s=vec3(0.); for(int x=-1;x<=1;x++) for(int y=-1;y<=1;y++){ vec3 c=min(texture2D(tC,vUv+vec2(x,y)*px*1.5).rgb,vec3(3.)); float l=max(c.r,max(c.g,c.b)); s+=c*smoothstep(.78,1.25,l);} gl_FragColor=vec4(s/9.,1.); }`;
const GAUSS = `varying vec2 vUv; uniform sampler2D tC; uniform vec2 dir; void main(){ vec3 s=vec3(0.); float w=0.; for(int i=-12;i<=12;i++){ float g=exp(-float(i*i)/50.); s+=texture2D(tC,vUv+dir*float(i)).rgb*g; w+=g;} gl_FragColor=vec4(s/w,1.); }`;
const SMALL = `varying vec2 vUv; uniform sampler2D tC; uniform vec2 px; void main(){ vec3 s=vec3(0.); for(int x=-1;x<=1;x++) for(int y=-1;y<=1;y++) s+=min(texture2D(tC,vUv+vec2(x,y)*px*1.33).rgb,vec3(1.)); s/=9.; s=mix(s*12.92,1.055*pow(max(s,vec3(0.)),vec3(1./2.4))-.055,step(.0031308,s)); gl_FragColor=vec4(vec3(dot(s,vec3(.299,.587,.114))),1.); }`;
// light rays: the bright parts of the picture smeared away from the sun's place, as if through haze
const RAYS = `varying vec2 vUv; uniform sampler2D tC; uniform vec3 glare; void main(){ vec2 d=(vUv-glare.xy)/48.*.92, u=vUv; float k=1., w=0.; vec3 s=vec3(0.); for(int i=0;i<48;i++){ u-=d; vec2 e=step(vec2(0.),u)*step(u,vec2(1.)); s+=texture2D(tC,u).rgb*k*e.x*e.y; w+=k; k*=.955; } gl_FragColor=vec4(s/w,1.); }`;
const GRADE = `
varying vec2 vUv; uniform sampler2D tC,tB,tR; uniform sampler2D tS; uniform vec2 px; uniform vec3 lo,hi,sunc,glare; uniform float contrast,sat,warm,vignette,bloom,clarity,sharp,tone,weight,gamma,rays,lift;
vec3 enc(vec3 c){ return mix(c*12.92,1.055*pow(max(c,vec3(0.)),vec3(1./2.4))-.055,step(.0031308,c)); }
void main(){
  vec3 c=texture2D(tC,vUv).rgb+texture2D(tB,vUv).rgb*bloom+texture2D(tR,vUv).rgb*sunc*rays;
  c=enc(c); vec3 o=max(c-.86,0.); c=min(c,.86)+.14*(1.-exp(-o/.14)); c=pow(max(c,vec3(0.)),vec3(gamma)); const vec3 Y=vec3(.299,.587,.114);
  // fine detail, then local contrast
  float l=dot(c,Y), n=0.; for(int i=0;i<8;i++){ float a=float(i)*.7854; n+=dot(min(enc(texture2D(tC,vUv+vec2(cos(a),sin(a))*1.5*px).rgb),1.),Y)/8.; }
  c+=clamp(l-n,-.12,.12)*sharp; c+=clamp(l-texture2D(tS,vUv).r,-.28,.28)*clarity*smoothstep(0.,.25,l)*(1.-.5*smoothstep(.75,1.,l));
  // light spilling in from the sun's side, with faint rays
  vec2 g=(vUv-glare.xy)*vec2(.5625,1.); float r=length(g), an=atan(g.y,g.x), ray=.80+.20*sin(an*23.+1.)*sin(an*11.+2.); c=1.-(1.-c)*(1.-sunc*clamp(glare.z*(.62*exp(-r*r/.16)+.30*exp(-r*r/.9)*ray),0.,1.));
  // cool darks, warm lights
  l=clamp(dot(c,Y),0.,1.); c=mix(c,c*.55+(lo/max(dot(lo,Y),.02)*l)*.45,tone*(1.-l)*(1.-l)*1.6); c=mix(c,c*(hi/dot(hi,Y)),tone*l*1.6*smoothstep(.2,.8,l));
  l=dot(c,Y); float hue=max(c.r,max(c.g,c.b))-min(c.r,min(c.g,c.b)); c=mix(vec3(l),c,1.+(sat-1.)*(1.4-hue)); c=(c-.5)*contrast+.5; c*=vec3(1.+warm,1.,1.-warm);
  vec2 q=(vUv-.5)*vec2(.86,1.); float v=smoothstep(.30,.74,length(q)); c*=1.-vignette*v;
  // the darkest parts never go black: they lean to the sky's colour (cool blue-violet shadows)
  l=clamp(dot(c,Y),0.,1.); c+=lift*pow(1.-l,3.)*lo/max(max(lo.r,max(lo.g,lo.b)),.02);
  gl_FragColor=vec4(clamp(c,0.,1.),weight);
}`;

// a thin edge of sky light on upright shapes, so they stand out from what is behind them
const CEL = {value: 1};
const RIM = (s) => {
  // light falls in clear steps: shade, half light, full light, and hot near a fire
  s.uniforms.uKey = CEL; s.fragmentShader = 'uniform float uKey;\n' + s.fragmentShader.replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
    { vec3 dd=reflectedLight.directDiffuse; float al=max(diffuseColor.r,max(diffuseColor.g,diffuseColor.b))*(1.-metalnessFactor)+.02, e=max(dd.r,max(dd.g,dd.b))*3.14159/al, q=e/uKey;
      float b=smoothstep(.02,.34,q)*.46+smoothstep(.30,.80,q)*.50+smoothstep(1.0,1.7,q)*.45+smoothstep(2.2,2.8,q)*.6; reflectedLight.directDiffuse*=b/max(q,.02);
      vec3 sp=reflectedLight.directSpecular; float m=max(sp.r,max(sp.g,sp.b)); reflectedLight.directSpecular*=smoothstep(.22,.30,m)*min(1.,.6/max(m,.01)); }`);
  s.fragmentShader = s.fragmentShader.replace('#include <opaque_fragment>', `{ vec3 nw=inverseTransformDirection(normal,viewMatrix); float e=smoothstep(.42,.5,pow(1.-clamp(dot(normalize(vViewPosition),normal),0.,1.),3.5))*.55; outgoingLight+=(diffuseColor.rgb*.7+.12)*vec3(.80,.92,1.)*e*.34*(1.-abs(nw.y)*.8); }\n#include <opaque_fragment>`); };

// clouds and vapour (materials hv_...): their light is painted; the edge melts into the colour behind them, thin vapour grows see-through towards its edge
// small round heads over the big ones, as cauliflower has them: a tile of domes (red, green = slope, blue = height) laid over the clouds from three sides
const SUNV = {value: new THREE.Vector3(0, 1, 0)};
let DOMES = null;
const domes = () => { if (DOMES) return DOMES;
  const n = 512, h = new Float32Array(n * n), px = new Uint8Array(n * n * 4); let q = 7; const r = () => (q = (q * 16807) % 2147483647) / 2147483647;
  for (const [count, a, b, w] of [[34, .11, .20, 1], [120, .045, .085, .50]]) {
    const g = new Float32Array(n * n);
    for (let k = 0; k < count; k++) { const cx = r() * n, cy = r() * n, R = (a + (b - a) * r()) * n, m = Math.ceil(R);
      for (let y = -m; y <= m; y++) for (let x = -m; x <= m; x++) { const t = 1 - (x * x + y * y) / (R * R); if (t <= 0) continue;
        const i = ((Math.floor(cy) + y + 2 * n) % n) * n + (Math.floor(cx) + x + 2 * n) % n; g[i] = Math.max(g[i], t * (1.35 - .35 * t) * R / n); } }
    for (let i = 0; i < n * n; i++) h[i] += g[i] * w; }
  let top = 0; for (const v of h) top = Math.max(top, v);
  const at = (x, y) => h[((y + n) % n) * n + (x + n) % n];
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = (y * n + x) * 4, e = (v) => Math.max(0, Math.min(255, 127.5 + 60 * v * n / 4));
    px[i] = e(at(x + 2, y) - at(x - 2, y)); px[i + 1] = e(at(x, y + 2) - at(x, y - 2)); px[i + 2] = 255 * at(x, y) / top; px[i + 3] = 255; }
  const t = DOMES = new THREE.DataTexture(px, n, n); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true; return t; };
const TRAIL = {uTa: {value: new THREE.Color()}, uTb: {value: new THREE.Color()}, uNoise: {value: null}};
const VAPOUR = (s) => {                                         // a vapour trail: uv.x = age. Tight and white at its head, wide, torn and thin at its old end, lit on the sun's side
  Object.assign(s.uniforms, TRAIL, {uSunV: SUNV});
  s.vertexShader = 'varying vec3 vCN, vCP, vWN, vOP; varying float vAge;\n' + s.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\n vOP = position; vAge = uv.x; vWN = mat3(modelMatrix) * normal; vCN = normalMatrix * normal; vCP = -mvPosition.xyz;');
  s.fragmentShader = 'precision highp sampler3D; uniform sampler3D uNoise; uniform vec3 uTa, uTb, uSunV; varying vec3 vCN, vCP, vWN, vOP; varying float vAge;\n' + s.fragmentShader.replace('#include <opaque_fragment>', `{ float nv = abs(dot(normalize(vCN), normalize(vCP))), a = clamp(vAge, 0., 1.);
    outgoingLight = mix(uTb, uTa, smoothstep(-.7, .8, dot(normalize(vWN), uSunV))); float n = texture(uNoise, vOP / 46.).r * .7 + texture(uNoise, vOP / 19. + .4).g * .3;
    diffuseColor.a = .82 * smoothstep(0., .9, nv - a * .40 * n) * mix(1., .20, pow(a, .7)) * smoothstep(0., .04, 1. - a) * (1. - smoothstep(.55, 1.45, n * a * 1.6)); }
    #include <opaque_fragment>`); };
const CLOUD = (d, far) => (s) => {
  s.uniforms.uEdge = {value: lin(d.color)}; s.uniforms.uSunV = SUNV; s.uniforms.uDomes = {value: domes()}; s.uniforms.uPer = {value: far ? 150 : 46};
  s.vertexShader = 'varying vec3 vCN, vCP, vWN, vOP;\n' + s.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
    { vec3 cn = normal, op = position;
    #ifdef USE_INSTANCING
      cn = mat3(instanceMatrix) * cn; op *= length(instanceMatrix[1].xyz);
    #endif
    vOP = op; vWN = mat3(modelMatrix) * cn; vCN = normalMatrix * cn; vCP = -mvPosition.xyz; }`);
  s.fragmentShader = 'uniform vec3 uEdge, uSunV; uniform sampler2D uDomes; uniform float uPer; varying vec3 vCN, vCP, vWN, vOP;\n' + s.fragmentShader.replace('#include <map_fragment>', d.alpha < 1 ? '#include <map_fragment>' : `
    { vec3 wn = normalize(vWN), k = pow(abs(wn), vec3(3.)); k /= k.x + k.y + k.z; vec3 g = vec3(0.); float hh = 0.;
      for (int o = 0; o < 2; o++) { vec3 p = vOP / uPer * (o == 0 ? 1. : 2.63) + float(o) * .37; float w = o == 0 ? 1. : .22;
        vec3 a = texture2D(uDomes, p.zy).rgb, b = texture2D(uDomes, p.xz + .31).rgb, c = texture2D(uDomes, p.xy + .67).rgb;
        g += w * (k.x * vec3(0., a.g - .5, a.r - .5) + k.y * vec3(b.r - .5, 0., b.g - .5) + k.z * vec3(c.r - .5, c.g - .5, 0.)); hh += w * (k.x * a.b + k.y * b.b + k.z * c.b); }
      vec3 bn = normalize(wn - g * 1.15); float lit = vMapUv.x, open = smoothstep(.12, .62, lit);
      lit += (dot(bn, uSunV) - dot(wn, uSunV)) * mix(.10, .58, open) + (bn.y - wn.y) * mix(.16, .05, open) + (hh - .60) * .20;
      diffuseColor *= texture2D(map, vec2(clamp(lit, .01, .99), vMapUv.y)); }`).replace('#include <opaque_fragment>', `{ float nv = abs(dot(normalize(vCN), normalize(vCP)));
    ${d.alpha < 1 ? 'outgoingLight = uEdge; diffuseColor.a *= smoothstep(.0, .85, nv);' : `outgoingLight = mix(outgoingLight, uEdge, pow(1. - nv, 3.4) * ${far ? '.40' : '.46'} * mix(.12, 1., smoothstep(.22, .66, vMapUv.x)));`} }
    #include <opaque_fragment>`).replace('#include <fog_fragment>', far ? `#ifdef USE_FOG
      gl_FragColor.rgb = mix(gl_FragColor.rgb, fogColor, .5 * (1. - exp(-fogDensity * fogDensity * vFogDepth * vFogDepth)));
    #endif` : '#include <fog_fragment>'); };

// land seen from the air (materials sk_...): with distance it loses colour first, then turns into the blue (in the evening mauve) of the air, then into the haze of the horizon
const HAZE = {value: new THREE.Color()};
const AIR = (s) => { s.uniforms.uNear = HAZE; s.fragmentShader = 'uniform vec3 uNear;\n' + s.fragmentShader.replace('#include <fog_fragment>', `#ifdef USE_FOG
    { float k = .70 * (1. - exp(-max(vFogDepth - 160., 0.) * sqrt(fogDensity / .00115) / 580.)); vec3 a = gl_FragColor.rgb; a = mix(a, vec3(dot(a, vec3(.30, .59, .11))), k * .18);
      gl_FragColor.rgb = mix(a, mix(uNear, fogColor, smoothstep(150., 700., vFogDepth)), k);
      gl_FragColor.rgb = mix(gl_FragColor.rgb, fogColor, smoothstep(520., 860., vFogDepth)); }
    #endif`); };

// leaves and grass: seen from both sides, shaded by the crown's own direction, a little sun shining through, swaying in a light wind
const LEAF = (d, clock) => (s) => {
  RIM(s); s.uniforms.uT = clock; s.uniforms.uWind = {value: d.wind || 0};
  s.vertexShader = 'uniform float uT, uWind;\n' + s.vertexShader.replace('#include <project_vertex>', `vec4 mvPosition = vec4( transformed, 1.0 );
    #ifdef USE_INSTANCING
      mvPosition = instanceMatrix * mvPosition;
    #endif
    if (uWind > 0.) { float ph = mvPosition.x*.55+mvPosition.z*.43, k = uWind*${d.root ? 'uv.y*uv.y' : '1.'};
      mvPosition.xyz += k*vec3(.7*sin(uT*1.25+ph)+.4*sin(uT*2.7+ph*2.3+mvPosition.y*1.7)+.25, .30*sin(uT*2.1+ph*1.9+mvPosition.y), .55*cos(uT*1.55+ph*1.4+mvPosition.y*.9)); }
    mvPosition = modelViewMatrix * mvPosition; gl_Position = projectionMatrix * mvPosition;`);
  if (d.leafy) s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n normal = normalize( vNormal );')
    .replace('#include <opaque_fragment>', `#if NUM_DIR_LIGHTS > 0
      { float th = pow(clamp(dot(-normalize(vViewPosition), directionalLights[0].direction)*.5+.5,0.,1.),3.); outgoingLight += diffuseColor.rgb*vec3(1.05,1.0,.45)*th*directionalLights[0].color*.10; }
    #endif
    #include <opaque_fragment>`);
};

// soft clouds (materials with .vol, made by heaven.volume): each is a small 3D picture in a box: red = how deep inside, green = the sun it gets, blue = the open sky it sees.
// The ray steps through the box and adds up thin layers of vapour. All boxes go, far to near, into a picture of their own; that is laid over sky and land before anything near is drawn.
const VOLV = `varying vec3 vW; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`;
const VOLF = `
precision highp sampler3D;
varying vec3 vW; uniform sampler3D uVol, uNoise; uniform vec3 uN, uLo; uniform float uStep, uH, uS, uFm, uFloor, uFog; uniform mat4 uInv;
uniform vec3 uSun, cSun, cHalf, cShade, cFoot, cHaze;
float LB, LF;
vec3 at(vec3 p){ return texture(uVol,((p-uLo)/uStep+.5)/uN).rgb; }
float shp(vec3 p){ return at(p).r*.25-.10; }
float dsp(float s, vec3 p){ return s-.13*(texture(uNoise,p/LB).r-.52); }
float bil(vec3 p){ return texture(uNoise,p/LF+vec3(.3,.1,.7)).g-.5; }      // the billows are measured partly in metres: a small cloud gets few broad ones, a great one many
void main(){
  vec3 d=normalize(vW-cameraPosition), o=(uInv*vec4(cameraPosition,1.)).xyz, e=mat3(uInv)*d, S=normalize(mat3(uInv)*uSun);
  LB=82.8*pow(uH/72.,.70); LF=29.5*pow(uH/72.,.45); float kS=pow(72./max(uH,72.),.8);      // the skin of a great tower stays as thin in metres as that of a smaller cloud
  vec3 iv=1./(e+vec3(lessThan(abs(e),vec3(1e-7)))*1e-7), a=(uLo-o)*iv, b=(uLo+(uN-1.)*uStep-o)*iv, lo=min(a,b), hi=max(a,b);
  float t0=max(max(max(lo.x,lo.y),lo.z),.5), t1=min(min(hi.x,hi.y),hi.z); if(d.y<-1e-4) t1=min(t1,(uFloor-cameraPosition.y)/d.y);
  if(t1<=t0) discard;
  float M=uH*uS, dt=.011*M*kS, t=t0+dt*fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715)))), T=1., mu=max(dot(d,uSun),0.); mu=mu*mu*mu; mu*=mu; vec3 C=vec3(0.), c=vec3(0.);
  for(int i=0;i<420;i++){ if(t>t1||T<.02) break;
    vec3 p=o+e*t, v=at(p); float s=v.r*.25-.10; if(s>.09){ t+=max((s-.07)*M*.9,dt); continue; }
    float m=bil(p), q=dsp(s,p)-.033*m, hh=clamp(p.y/uH,0.,1.), sf=.017*kS*(1.+.5*(1.-smoothstep(.02,.20,hh))), r=1.-smoothstep(-sf,0.,q);
    if(r<.002){ t+=max(dt*.6,q*M*.5); continue; }
    if(T>.12){      // what lies deeper hardly shows and keeps the colour of the skin
    vec3 p2=p+S*.075*uH, p3=p+S*.022*uH*kS; float q2=dsp(shp(p2),p2), r2=1.-smoothstep(-.07,.02,q2), lam=clamp(.5+(q2-q)/.15,0.,1.), rel=clamp(.5+(dsp(shp(p3),p3)-.033*bil(p3)-q)/(.05*kS),0.,1.);      // lam: which way a whole lobe faces, rel: the small billows on it
    float cr=(.72+.28*smoothstep(-.30,.06,m))*(.70+.30*smoothstep(-.22,.04,texture(uNoise,p/LB).r-.52));      // the folds between lobes lie in shade
    float li=min(v.g*1.35,1.)*(.35+.65*exp(-2.4*r2))*(.30+.70*lam)*(.62+.38*rel)*cr*1.12; li=clamp(.8*li+.26*v.b*cr*(.5+.5*rel+.5*lam)+.20*(hh-.62),0.,1.);
    float m1=smoothstep(.12,.46,li), m2=smoothstep(.45,1.0,li), bn=(1.-smoothstep(0.,.30,hh))*.45*(1.-m2);
    c=mix(mix(mix(cShade,cHalf,m1),cSun,m2),cFoot,bn)*mix(.62+.38*v.b,.82+.18*v.b,m2)*(1.+.3*mu*(1.-r));
    float g=uFog*uFm*t; c=mix(cHaze,c,exp(-g*g)); }
    float al=1.-exp(-70.*r*dt/(M*kS)); C+=T*al*c; T*=1.-al; t+=dt; }
  gl_FragColor=vec4(C,1.-T); }`;
const OVER = `varying vec2 vUv; uniform float uZ; void main(){ vUv=uv; gl_Position=vec4(position.xy,uZ,1.); }`;
const VEIL = `varying vec2 vUv; uniform sampler2D tV; uniform vec2 px; void main(){ vec4 s=vec4(0.); float w=0.; for(int x=-2;x<=2;x++) for(int y=-2;y<=2;y++){ float g=exp(-float(x*x+y*y)*1.1); s+=texture2D(tV,vUv+vec2(x,y)*px)*g; w+=g; } gl_FragColor=s/w; }`;
const FARZ = `varying vec2 vUv; uniform sampler2D tV; void main(){ if(texture2D(tV,vUv).a<.5) discard; gl_FragColor=vec4(0.); }`;      // behind a cloud there is nothing whose outlines or contact shade may show
// see-through things that lie behind the clouds are drawn with the solid ones, so that the clouds can go over them
const EARLY = (m) => { if (!m.transparent) return; m.transparent = false; if (m.blending === THREE.NormalBlending) Object.assign(m, {blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor}); };

export class Stage {
  constructor(canvas, url) {
    this.url = url; this.canvas = canvas;
    const r = this.r = new THREE.WebGLRenderer({canvas, antialias: false, preserveDrawingBuffer: true, alpha: false, powerPreference: 'high-performance'});
    r.setPixelRatio(1); r.autoClear = false; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.toneMapping = THREE.NoToneMapping;
    this.tl = new THREE.TextureLoader(); this.clock = {value: 0}; this.worlds = {}; this.tex = {}; this.fq = {};
    this.cam = new THREE.PerspectiveCamera(40, 9 / 16, .1, 900);
    this.max = r.capabilities.getMaxAnisotropy();
  }

  async load(job) {
    this.job = job; const {w, h} = job; this.w = w; this.h = h; this.r.setSize(w, h, false);
    const rt = (a, b, o) => new THREE.WebGLRenderTarget(a, b, {type: THREE.HalfFloatType, ...o});
    this.I = rt(w, h); this.A = rt(w, h, {samples: 4, depthTexture: new THREE.DepthTexture(w, h, THREE.UnsignedIntType)});
    this.B = rt(w, h); this.b1 = rt(w / 4 | 0, h / 4 | 0); this.b2 = rt(w / 4 | 0, h / 4 | 0); this.b3 = rt(w / 4 | 0, h / 4 | 0);
    this.qs = new THREE.Scene(); this.qm = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); this.qm.frustumCulled = false; this.qs.add(this.qm); this.qc = new THREE.Camera();
    const mk = (f, u, o) => new THREE.ShaderMaterial({vertexShader: QUAD, fragmentShader: f, uniforms: Object.fromEntries(Object.entries(u).map(([k, v]) => [k, {value: v}])), depthTest: false, depthWrite: false, ...o});
    const eye = {tC: null, tD: null, tO: null, px: new THREE.Vector2(1 / w, 1 / h), near: .1, far: 900, tanF: 1, aspect: w / h, focus: 10, blur: 0, ao: 1};
    this.O = rt(w / 2, h / 2); this.shade = mk(SHADE, eye); this.lens = mk(LENS, eye); this.lines = mk(LINES, eye);
    this.bright = mk(BRIGHT, {tC: null, px: new THREE.Vector2(1 / w, 1 / h)}); this.small = mk(SMALL, {tC: null, px: new THREE.Vector2(1 / w, 1 / h)}); this.gauss = mk(GAUSS, {tC: null, dir: new THREE.Vector2()}); this.rays = mk(RAYS, {tC: null, glare: new THREE.Vector3()});
    this.grade = mk(GRADE, {tC: null, tB: null, tS: null, px: new THREE.Vector2(1 / w, 1 / h), lo: new THREE.Vector3(), hi: new THREE.Vector3(1, 1, 1), sunc: new THREE.Vector3(), glare: new THREE.Vector3(), contrast: 1, sat: 1, warm: 0, vignette: .3, bloom: .3, clarity: 0, sharp: 0, tone: 0, gamma: 1, weight: 1, tR: null, rays: 0, lift: 0}, {transparent: true, blending: THREE.NormalBlending});
    this.fx = new Float32Array(await (await fetch(this.url('fx.bin'))).arrayBuffer());
    this.recent = [];
    this.V = rt(w * 2 / 3 | 0, h * 2 / 3 | 0, {depthBuffer: false}); this.vc = new THREE.PerspectiveCamera(40, 9 / 16, .1, 5000); this.vols = {};
    this.canvas.addEventListener('webglcontextlost', () => { this.lost = true; });
  }

  texture(name, rep = true, data = false) {
    if (!this.tex[name]) this.tex[name] = this.tl.loadAsync(this.url('tex/' + name)).then((t) => {
      t.colorSpace = data ? THREE.NoColorSpace : THREE.SRGBColorSpace; t.anisotropy = this.max; if (rep) t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
    });
    return this.tex[name];
  }

  // a 3D picture, stored as its slices side by side in an ordinary one
  async solid(name, [nx, ny, nz], rep = false) {
    const im = await createImageBitmap(await (await fetch(this.url('tex/' + name))).blob(), {premultiplyAlpha: 'none', colorSpaceConversion: 'none'});
    const k = new OffscreenCanvas(im.width, im.height).getContext('2d', {willReadFrequently: true}); k.drawImage(im, 0, 0); const W = im.width, a = k.getImageData(0, 0, W, im.height).data, cols = W / nx, out = new Uint8Array(nx * ny * nz * 4); im.close();
    for (let z = 0, q = 0; z < nz; z++) { const X = (z % cols) * nx, Y = Math.floor(z / cols) * ny; for (let y = 0; y < ny; y++, q += nx * 4) { const f = ((Y + y) * W + X) * 4; out.set(a.subarray(f, f + nx * 4), q); } }
    const t = new THREE.Data3DTexture(out, nx, ny, nz); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; if (rep) t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.needsUpdate = true; return t;
  }

  async material(name, d) {
    let map = d.tex && d.kind !== 'sky' ? await this.texture(d.tex) : null; // skies are large: need() loads one when a shot uses it
    const own = (t) => { if (t && d.flow) { t = t.clone(); t.needsUpdate = true; t.userData.flow = d.flow; this.flows.push(t); } return t; }; map = own(map);
    let m;
    if (d.kind === 'std') {
      m = new THREE.MeshStandardMaterial({color: lin(d.color), map, roughness: d.rough, metalness: d.metal * .6});
      if (d.nrm) { m.normalMap = own(await this.texture(d.nrm, true, true)); m.normalScale.setScalar(d.bump * .55); m.roughnessMap = own(await this.texture(d.gls, true, true)); m.roughness = Math.min(1, d.rough * 1.2); }
      m.onBeforeCompile = RIM;
      if (d.leafy || d.wind) { m.onBeforeCompile = LEAF(d, this.clock); m.customProgramCacheKey = () => `leaf${d.leafy ? 1 : 0}${d.root ? 1 : 0}`; if (d.leafy) { m.side = THREE.DoubleSide; m.shadowSide = THREE.DoubleSide; } }
      if (d.emit) { m.emissive = lin(d.color); m.emissiveIntensity = d.emit; }
      if (d.lit) { m.emissiveMap = await this.texture(d.lit); m.emissive = lin('#ffffff'); m.emissiveIntensity = 0; m.userData.lit = true; }
      m.userData.env = d.flow ? .42 : d.rough < .2 ? .75 : d.rough < .34 || d.metal > .25 ? .55 : .24;
    } else {
      m = new THREE.MeshBasicMaterial({color: lin(d.color), map});
      if (d.kind === 'flat' && d.emit) m.color.multiplyScalar(d.emit);
      if (d.kind === 'sky') m.fog = false;
      if (name.startsWith('hv_')) { m.color.set('#ffffff'); const far = name.startsWith('hv_cloudfar'); if (name.endsWith('_nofog')) m.fog = false; m.onBeforeCompile = d.noise ? VAPOUR : CLOUD(d, far); m.customProgramCacheKey = () => d.noise ? 'vapour' : `cloud${d.alpha < 1 ? 1 : 0}${far ? 1 : 0}`; }
    }
    if (d.kind === 'glow') { m.blending = THREE.AdditiveBlending; m.transparent = true; m.depthWrite = false; m.opacity = d.alpha; m.side = THREE.DoubleSide; m.fog = false; }
    else if (d.alpha < 1) { m.transparent = true; m.opacity = d.alpha; m.depthWrite = false; }
    if (name.startsWith('sk_') && d.kind !== 'glow') { const was = m.onBeforeCompile, key = m.customProgramCacheKey(); m.onBeforeCompile = (s, r) => { was.call(m, s, r); AIR(s); }; m.customProgramCacheKey = () => 'air' + d.kind + (d.leafy || d.wind ? key : ''); }
    m.name = name; return m;
  }

  async world(name) {
    const J = await (await fetch(this.url(`scene/${name}.json`))).json(); const B = await (await fetch(this.url(`scene/${name}.bin`))).arrayBuffer();
    const W = {scene: new THREE.Scene(), nodes: {}, mats: {}, base: J.nodes, sky: {}, pool: [], inst: {}}; this.flows = W.flows = [];
    for (const k in J.mats) if (!J.mats[k].vol && (J.parts.some((p) => p.mat === k) || k === 'foam')) W.mats[k] = await this.material(k, J.mats[k]);
    W.all = J.mats; W.root = new THREE.Group(); W.scene.add(W.root);
    for (const k in J.nodes) { W.nodes[k] = new THREE.Group(); W.nodes[k].rotation.order = 'YXZ'; }
    for (const k in J.nodes) (W.nodes[J.nodes[k].parent] || W.root).add(W.nodes[k]);
    const vk = Object.keys(J.mats).find((k) => J.mats[k].vol), soft = {}, under = (n) => { for (; n; n = J.nodes[n]?.parent) if (n === 'land') return true; return false; };
    if (Object.values(J.mats).some((d) => d.noise)) { const n = Object.values(J.mats).find((d) => d.noise).noise; this.noise = this.noise || await this.solid(n, [64, 64, 64], true); }
    if (vk) { const c = () => ({value: new THREE.Color()}); W.vol = {scene: new THREE.Scene(), list: [], tex: [], u: {uNoise: {value: this.noise}, uFloor: {value: -1e4}, uFog: {value: 0}, uSun: {value: new THREE.Vector3()}, cSun: c(), cHalf: c(), cShade: c(), cFoot: c(), cHaze: c()}};
      const tV = {value: this.V.texture}, px = {value: new THREE.Vector2(1 / this.V.width, 1 / this.V.height)}, flat = {vertexShader: OVER, depthFunc: THREE.AlwaysDepth, transparent: false};
      const a = new THREE.ShaderMaterial({...flat, fragmentShader: VEIL, uniforms: {tV, px, uZ: {value: 0}}, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor});
      const b = new THREE.ShaderMaterial({...flat, fragmentShader: FARZ, uniforms: {tV, uZ: {value: .99998}}, depthWrite: true, colorWrite: false});
      W.vol.quads = [a, b].map((m, i) => { const q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), m); q.frustumCulled = false; q.renderOrder = -4.5 + i * .05; W.scene.add(q); return q; }); }
    for (const p of J.parts) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(B, p.v, p.nv * 3), 3)); g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(B, p.n, p.nv * 3), 3));
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(B, p.uv, p.nv * 2), 2)); g.setIndex(new THREE.BufferAttribute(new Uint32Array(B, p.i, p.ni), 1));
      let m; const dv = J.mats[p.mat].vol;
      if (dv) {                                                    // one box per copy; they are placed and sorted for every plate
        if (!soft[p.mat]) { soft[p.mat] = await this.solid(J.mats[p.mat].tex, dv.n); W.vol.tex.push(soft[p.mat]); }
        W.vol.tint = J.mats[p.mat].tint; const M = new Float32Array(B, p.m, p.inst * 16);
        for (let i = 0; i < p.inst; i++) {
          const mat = new THREE.ShaderMaterial({vertexShader: VOLV, fragmentShader: VOLF, side: THREE.BackSide, transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
            uniforms: {...W.vol.u, uVol: {value: soft[p.mat]}, uN: {value: new THREE.Vector3(...dv.n)}, uLo: {value: new THREE.Vector3(...dv.lo)}, uStep: {value: dv.step}, uH: {value: dv.H}, uS: {value: 1}, uFm: {value: dv.fog}, uInv: {value: new THREE.Matrix4()}}});
          const q = new THREE.Mesh(g, mat); q.matrixAutoUpdate = q.matrixWorldAutoUpdate = false; W.vol.scene.add(q); W.vol.list.push({q, node: W.nodes[p.node] || W.root, m: new THREE.Matrix4().fromArray(M, i * 16)}); }
        continue; }
      if (p.inst) {
        m = new THREE.InstancedMesh(g, W.mats[p.mat], p.inst); m.instanceMatrix = new THREE.InstancedBufferAttribute(new Float32Array(B, p.m, p.inst * 16), 16);
        if (p.c !== null) m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(B, p.c, p.inst * 3), 3);
      } else m = new THREE.Mesh(g, W.mats[p.mat]);
      const k = J.mats[p.mat].kind; m.castShadow = p.shadow && k === 'std'; m.receiveShadow = k === 'std' && !/_(disc|blur\d)$/.test(p.mat); m.frustumCulled = false;
      if (k === 'sky') { W.sky[p.mat.slice(4)] = m; m.renderOrder = -5; }
      else if (J.mats[p.mat].alpha < 1 && k === 'flat' && p.mat.startsWith('sk_')) m.renderOrder = -1;      // see-through layers on far-off land come first, or they paint over everything see-through that is nearer
      else if (/_(disc|blur\d)$/.test(p.mat)) m.renderOrder = 3;      // the veil of a running propeller goes over the people behind it
      if (W.vol && under(p.node)) { EARLY(m.material); m.renderOrder = m.renderOrder === -1 ? -4.7 : -4.8; }      // sky, land, trails, clouds, and then all that is near
      if (W.vol && /^hv_(trail|bomber)/.test(p.mat)) { EARLY(m.material); m.renderOrder = -4.6; }
      (W.nodes[p.node] || W.root).add(m);
    }
    W.sun = new THREE.DirectionalLight('#fff', 1); W.sun.castShadow = true; W.sun.shadow.mapSize.set(4096, 4096); W.sun.shadow.normalBias = .03; W.sun.shadow.bias = -.0004; W.sun.shadow.radius = 2.5;
    W.pts = [0, 1, 2, 3, 4, 5].map(() => { const q = new THREE.PointLight('#fff', 0, 14, 2); W.scene.add(q); return q; });
    W.hemi = new THREE.HemisphereLight('#fff', '#fff', 1); W.scene.add(W.sun, W.sun.target, W.hemi); W.scene.fog = new THREE.FogExp2('#fff', .001);
    const bt = await this.texture('blob.png', false); W.blobM = new THREE.MeshBasicMaterial({map: bt, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4});
    W.env = {}; W.files = new Set(['blob.png']);
    for (const k in W.mats) for (const q of ['tex', 'nrm', 'gls', 'lit']) if (J.mats[k][q]) W.files.add(J.mats[k][q]);
    this.worlds[name] = W;
  }

  // Graphics memory is small: a place and its sky are loaded when a shot needs them, and the least recent place is dropped.
  async need(name, look) {
    this.recent = [name, ...this.recent.filter((k) => k !== name)];
    if (!this.worlds[name]) {
      for (const k of this.recent.splice(2)) this.drop(k);
      await this.world(name);
    }
    const W = this.worlds[name];
    if (!W.env[look] && W.sky[look]) {
      const m = W.sky[look].material, pm = new THREE.PMREMGenerator(this.r);
      m.map = await this.texture(W.all['sky_' + look].tex); m.needsUpdate = true;
      const t = m.map.clone(); t.mapping = THREE.EquirectangularReflectionMapping; t.needsUpdate = true;
      W.env[look] = pm.fromEquirectangular(t).texture; t.dispose(); pm.dispose(); // the reflections come from the sky
    }
  }

  drop(name) {
    const W = this.worlds[name]; if (!W) return;
    delete this.worlds[name];
    W.scene.traverse((o) => { if (o.geometry && !Object.values(this.fq).includes(o.geometry)) o.geometry.dispose(); });
    for (const k in W.mats) { const m = W.mats[k]; for (const q of ['map', 'normalMap', 'roughnessMap']) if (m[q] && m[q].userData.flow) m[q].dispose(); m.dispose(); }
    for (const k in W.env) W.env[k].dispose();
    if (W.sun.shadow.map) W.sun.shadow.map.dispose();
    if (W.vol) { W.vol.tex.forEach((t) => t.dispose()); W.vol.quads.forEach((q) => q.material.dispose()); W.vol.list.forEach(({q}) => { q.geometry.dispose(); q.material.dispose(); }); }
    for (const f of W.files) if (this.tex[f] && !Object.values(this.worlds).some((q) => q.files.has(f))) { this.tex[f].then((t) => t.dispose()); delete this.tex[f]; }
  }

  figure(W, i) {
    while (W.pool.length <= i) {
      const g = new THREE.PlaneGeometry(1, 1); const mat = new THREE.MeshBasicMaterial({transparent: true, alphaTest: .04, side: THREE.DoubleSide});
      const m = new THREE.Mesh(g, mat); m.rotation.order = 'YXZ';
      const sm = new THREE.Mesh(g, new THREE.MeshBasicMaterial({colorWrite: false, depthWrite: false, alphaTest: .5, side: THREE.DoubleSide})); sm.castShadow = true;
      const b = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), W.blobM); b.rotation.x = -Math.PI / 2; b.renderOrder = 1; m.renderOrder = 2;
      for (const q of [m, sm, b]) { q.frustumCulled = false; W.scene.add(q); }
      W.pool.push({m, sm, b});
    }
    return W.pool[i];
  }

  async sprites(p) { // fetch every drawn figure of a plate before drawing it
    return Promise.all(p.figs.map((f) => this.tl.loadAsync(this.url('spr/' + f.img)).then((t) => { t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = 4; return t; })));
  }

  shape(kind) {
    if (this.fq[kind]) return this.fq[kind];
    let g;
    if (kind === 'ball') g = new THREE.IcosahedronGeometry(1, 2);
    else if (kind === 'chip') g = new THREE.BoxGeometry(1, .6, .3);
    else if (kind === 'leaf') {                                 // an oak leaf, lightly folded along its middle vein, seen from both sides
      const w = [[-1, .04], [-.76, .24], [-.60, .13], [-.28, .42], [-.08, .22], [.26, .46], [.46, .24], [.72, .28], [1, .02]], v = [], i = [];
      for (const [y, x] of w) v.push(-x, y, .16 * x + .10 * y * y, 0, y, .10 * y * y, x, y, .16 * x + .10 * y * y);
      for (let k = 0; k < w.length - 1; k++) for (const c of [0, 1]) { const a = k * 3 + c, b = a + 1, d = a + 3, e = a + 4; i.push(a, b, d, b, e, d); }
      const n = v.length / 3, V = new Float32Array([...v, ...v]), I = [...i]; for (let k = 0; k < i.length; k += 3) I.push(i[k] + n, i[k + 2] + n, i[k + 1] + n);
      g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(V, 3)); g.setIndex(I); g.computeVertexNormals(); }
    else if (kind === 'drop') g = new THREE.SphereGeometry(1, 14, 10);
    else if (kind === 'bird_up' || kind === 'bird_down') {      // a bird seen from afar: two swept wings, raised or lowered
      const y = kind === 'bird_up' ? .45 : -.30, v = new Float32Array([0, 0, .25, 0, 0, -.2, -1, y, -.35, 0, 0, .25, 1, y, -.35, 0, 0, -.2]);
      g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(v, 3)); g.computeVertexNormals(); }
    else { g = new THREE.SphereGeometry(1, 22, 16); const a = g.attributes.position; for (let i = 0; i < a.count; i++) { const x = a.getX(i), y = a.getY(i), z = a.getZ(i); const k = 1 + .13 * Math.sin(x * 4.1 + 1) * Math.cos(y * 3.7) + .09 * Math.sin(z * 5.3 + y * 2); a.setXYZ(i, x * k, y * k, z * k); } g.computeVertexNormals(); }
    return (this.fq[kind] = g);
  }

  particles(W, p) {
    for (const k in W.inst) { W.inst[k].count = 0; W.inst[k].visible = false; }
    const need = {}; const id = (f, col, grow) => f.shape + col + (f.lit ? 'L' : '') + (grow ? 'i' : '') + f.alpha;
    for (const f of p.fx) { const a = id(f, f.color, 0), b = id(f, '#1b1420', 1); need[a] = (need[a] || 0) + f.n; if (f.ink) need[b] = (need[b] || 0) + f.n; }
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), E = new THREE.Euler(), P = new THREE.Vector3(), S = new THREE.Vector3();
    for (const f of p.fx) {
      const ink = f.ink ? [[f.color, 0], ['#1b1420', f.ink]] : [[f.color, 0]];
      for (const [col, grow] of ink) {
        const key = id(f, col, grow);
        let I = W.inst[key];
        if (!I || I.userData.cap < need[key]) {
          if (I) { W.scene.remove(I); I.dispose(); }
          const cap = Math.max(need[key], 64);
          const o = {color: lin(col)}; if (f.alpha < 1) { o.transparent = true; o.opacity = f.alpha; o.depthWrite = false; }
          const mat = grow ? new THREE.MeshBasicMaterial({...o, side: THREE.BackSide}) : f.lit ? new THREE.MeshStandardMaterial({...o, roughness: .7, emissive: lin(col), emissiveIntensity: f.emit || 0}) : new THREE.MeshBasicMaterial(o);
          if (!f.lit && f.emit) mat.color.multiplyScalar(f.emit);
          I = new THREE.InstancedMesh(this.shape(f.shape), mat, cap); I.userData.cap = cap; I.count = 0; I.frustumCulled = false; I.castShadow = f.lit && !grow && f.alpha === 1; I.receiveShadow = f.lit && !grow; W.scene.add(I); W.inst[key] = I;
        }
        const base = I.count; // several effects may share one look
        const n = Math.min(f.n, I.userData.cap - base);
        for (let i = 0; i < n; i++) { const o = f.off + i * 5, s = this.fx[o + 3], a = this.fx[o + 4]; P.set(this.fx[o], this.fx[o + 1], this.fx[o + 2]); if (f.shape[0] === 'b' && f.shape[1] === 'i') E.set(0, a, 0); else E.set(a, a * 1.7, a * .6); Q.setFromEuler(E); S.setScalar(s + (s > 0 ? grow : 0)); M.compose(P, Q, S); I.setMatrixAt(base + i, M); }
        I.count = base + n; I.visible = I.count > 0; I.instanceMatrix.needsUpdate = true;
      }
    }
  }

  pass(mat, target) { this.qm.material = mat; this.r.setRenderTarget(target); this.r.render(this.qs, this.qc); }

  clouds(W, look, L, c) {
    const v = W.vol, u = v.u, t = v.tint[look] || Object.values(v.tint)[0], n = W.nodes.land, r = this.r, cam = this.vc;
    cam.position.copy(c.position); cam.quaternion.copy(c.quaternion); cam.fov = c.fov; cam.aspect = c.aspect; cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    u.uFloor.value = n ? n.position.y + 3 : -1e4; u.uFog.value = L.haze[1]; u.uSun.value.fromArray(L.sundir).normalize(); u.cHaze.value.set(L.haze[0]); ['cSun', 'cHalf', 'cShade', 'cFoot'].forEach((k, i) => u[k].value.set(t[i]));
    W.root.updateMatrixWorld(true); let seen = 0; const O = new THREE.Vector3();
    for (const {q, node, m} of v.list) {
      q.visible = true; for (let a = node; a; a = a.parent) if (!a.visible) q.visible = false;
      q.matrixWorld.multiplyMatrices(node.matrixWorld, m); O.setFromMatrixPosition(q.matrixWorld); if (O.y < -300) q.visible = false; if (!q.visible) continue;
      const w = q.material.uniforms; w.uS.value = q.matrixWorld.getMaxScaleOnAxis(); w.uInv.value.copy(q.matrixWorld).invert(); q.material.uniformsNeedUpdate = true;
      if (!q.geometry.boundingSphere) q.geometry.computeBoundingSphere(); q.renderOrder = -O.copy(q.geometry.boundingSphere.center).applyMatrix4(q.matrixWorld).distanceTo(c.position); seen++; }
    v.quads.forEach((q) => { q.visible = seen > 0; }); r.setRenderTarget(this.V); r.setClearColor(0, 0); r.clear(); if (seen) r.render(v.scene, cam);
  }

  async plate(index, weight, first) {
    const p = this.job.plates[index], W = this.worlds[p.set], L = this.job.looks[p.look], c = this.cam, r = this.r;
    for (const k in W.sky) { W.sky[k].visible = k === p.look; W.sky[k].rotation.y = (p.t || 0) * .006; }   // clouds drift: something always moves
    W.sun.color.set(L.sunc); W.sun.intensity = L.key; W.hemi.color.set(L.shade); W.hemi.groundColor.set(L.bounce); W.hemi.intensity = L.fill * .86;
    const K = p.key; if (K) { W.sun.color.set(K[3]); W.sun.intensity = K[4]; W.hemi.intensity *= K[5]; }
    CEL.value = Math.max(W.sun.intensity, .6);
    W.pts.forEach((q, i) => { const s = (p.lights || [])[i]; q.intensity = s ? s[4] : 0; if (s) { q.position.set(s[0], s[1], s[2]); q.color.set(s[3]); q.distance = s[5]; } });
    W.scene.fog.color.set(L.haze[0]); W.scene.fog.density = L.haze[1];
    for (const k in W.mats) { const m = W.mats[k]; if (m.userData.lit) m.emissiveIntensity = L.lamps || 0; if (m.userData.env) { m.envMap = W.env[p.look]; m.envMapIntensity = m.userData.env; } }
    for (const k in W.nodes) { const q = p.nodes[k] || [...W.base[k].at, ...W.base[k].rot], n = W.nodes[k]; n.position.set(q[0], q[1], q[2]); n.rotation.set(q[3] * DEG, q[4] * DEG, q[5] * DEG); const z = q.length > 6 ? q.slice(6, 9) : W.base[k].scale || [1, 1, 1]; n.scale.set(...z.map((v) => Math.max(v, 1e-4))); n.visible = !p.hide.includes(k) && Math.max(...z) > .003; }
    this.clock.value = p.t || 0;
    for (const k in W.mats) if (W.all[k].kind === 'std') W.mats[k].color.set((p.mat && p.mat[k]) || W.all[k].color);
    for (const t of W.flows) t.offset.set((t.userData.flow[0] * p.t) % 1, (t.userData.flow[1] * p.t) % 1);
    const [x, y, z, tx, ty, tz, fov, roll] = p.cam;
    c.fov = fov; c.position.set(x, y, z); c.up.set(0, 1, 0); c.lookAt(tx, ty, tz); c.rotateZ(roll * DEG); c.updateProjectionMatrix(); c.updateMatrixWorld();
    // the shadow box follows what the camera is looking at
    const d = Math.hypot(tx - x, ty - y, tz - z), R = Math.min(60, Math.max(7, p.shade || 0, d * 1.5)), sd = K ? K.slice(0, 3) : L.sundir, sc = W.sun.shadow.camera;
    const tex = 2 * R / 4096, sn = (v) => Math.round(v / tex / 16) * tex * 16;
    W.sun.target.position.set(sn(tx), sn(ty), sn(tz)); SUNV.value.fromArray(sd).normalize(); W.sun.position.set(sn(tx) + sd[0] * 120, sn(ty) + sd[1] * 120, sn(tz) + sd[2] * 120);
    sc.left = sc.bottom = -R; sc.right = sc.top = R; sc.near = 10; sc.far = 260; sc.updateProjectionMatrix(); W.sun.shadow.normalBias = R * (/(^|_)sky/.test(p.set) ? .0008 : .0016);      // among the clouds the planes' raised plates cast fine shadows
    HAZE.value.copy(lin(L.haze[0])).multiplyScalar(.86).lerp(lin(L.shade), .36);
    const T = await this.sprites(p); const old = [];
    const sunYaw = Math.atan2(sd[0], sd[2]);
    W.pool.forEach((q) => { q.m.visible = q.sm.visible = q.b.visible = false; });
    p.figs.forEach((f, i) => {
      const q = this.figure(W, i), t = T[i]; old.push(t);
      const yaw = f.yaw * DEG, tl = f.tilt * DEG, ca = Math.cos(yaw), sa = Math.sin(yaw);
      const place = (m, a, b, z = 0) => { m.rotation.set(b, a, z * DEG); const oy = f.oy + f.h / 2, ox = f.ox + f.w / 2; const up = new THREE.Vector3(ox, oy, 0).applyEuler(m.rotation); m.position.set(f.x + up.x, f.y + up.y, f.z + up.z); m.scale.set(f.w, f.h, 1); };
      place(q.m, yaw, tl, f.roll || 0); q.m.material.map = t; q.m.material.color.set(f.tint); q.m.material.color.multiplyScalar(f.gain || 1); q.m.material.depthWrite = !f.gain; q.m.material.alphaTest = f.gain ? .002 : .04; const fog = !f.gain; Object.assign(q.m.material, fog ? {blending: THREE.NormalBlending} : {blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor}); if (q.m.material.fog !== fog) { q.m.material.fog = fog; q.m.userData.ok = false; } if (!q.m.userData.ok) q.m.material.needsUpdate = true; q.m.userData.ok = true; q.m.visible = true;
      let sy = sunYaw; if (Math.cos(sy - yaw) < 0) sy += Math.PI;
      if (f.roll) place(q.sm, yaw, tl, f.roll); else place(q.sm, sy, 0); q.sm.material.map = t; if (!q.sm.userData.ok) q.sm.material.needsUpdate = true; q.sm.userData.ok = true; q.sm.visible = f.sh > 0;
      q.b.position.set(f.x, f.y + .012, f.z); q.b.scale.set(.95 * f.sh, .55 * f.sh, 1); q.b.visible = f.sh > 0;
      void ca; void sa;
    });
    this.particles(W, p);
    if (W.vol) this.clouds(W, p.look, L, c);
    if (this.noise) for (const k in W.mats) { const q = W.all[k].tint; if (q) { const t = q[p.look] || Object.values(q)[0]; TRAIL.uTa.value.set(t[0]); TRAIL.uTb.value.set(t[1]); TRAIL.uNoise.value = this.noise; SUNV.value.fromArray(L.sundir).normalize(); } }
    r.setRenderTarget(this.A); r.setClearColor(L.haze[0], 1); r.clear(); r.render(W.scene, c);
    for (const m of [this.shade, this.lines, this.lens]) { const u = m.uniforms; u.tC.value = this.A.texture; u.tD.value = this.A.depthTexture; u.tO.value = this.O.texture; u.tanF.value = Math.tan(fov * DEG / 2); u.focus.value = p.focus; u.blur.value = p.blur; u.ao.value = p.set === 'seabed' ? .7 : 1; }
    this.shade.uniforms.tO.value = null; this.pass(this.shade, this.O);
    this.pass(this.lines, this.I); this.lens.uniforms.tC.value = this.I.texture; this.pass(this.lens, this.B);
    this.bright.uniforms.tC.value = this.B.texture; this.pass(this.bright, this.b1);
    const s = 4 / this.w, v = 4 / this.h;
    this.small.uniforms.tC.value = this.B.texture; this.pass(this.small, this.b3);
    for (const t of [this.b1, this.b3]) for (const k of [1, 2.6]) { this.gauss.uniforms.tC.value = t.texture; this.gauss.uniforms.dir.value.set(s * k, 0); this.pass(this.gauss, this.b2); this.gauss.uniforms.tC.value = this.b2.texture; this.gauss.uniforms.dir.value.set(0, v * k); this.pass(this.gauss, t); }
    this.rays.uniforms.tC.value = this.b1.texture; this.rays.uniforms.glare.value.fromArray(p.glare); this.pass(this.rays, this.b2);
    const g = this.grade.uniforms; g.tC.value = this.B.texture; g.tB.value = this.b1.texture; g.tS.value = this.b3.texture; g.tR.value = this.b2.texture; g.rays.value = (L.rays ?? .55) * p.glare[2]; g.lift.value = L.lift ?? 0; for (const k in L.grade) if (k === 'lo' || k === 'hi') g[k].value.fromArray(rgb(L.grade[k])); else g[k].value = L.grade[k]; g.sunc.value.fromArray(rgb(L.sunc)); g.glare.value.fromArray(p.glare); g.weight.value = weight;
    this.grade.transparent = !first; this.pass(this.grade, null);
    old.forEach((t) => t.dispose());
  }

  async frame(i) {
    const f = this.job.frames[i]; let seen = 0;
    for (const [p] of f.p) await this.need(this.job.plates[p].set, this.job.plates[p].look);
    for (const [p, w] of f.p) { seen += w; await this.plate(p, w / seen, seen === w); }
    const gl = this.r.getContext(); gl.finish();
    if (this.lost || gl.isContextLost()) throw new Error('GRAPHICS MEMORY LOST');
  }
}
