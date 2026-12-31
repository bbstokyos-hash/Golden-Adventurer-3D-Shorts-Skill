import React, {useEffect, useLayoutEffect, useRef, useState} from 'react';
import {AbsoluteFill, Composition, cancelRender, continueRender, delayRender, registerRoot, staticFile, useCurrentFrame} from 'remotion';
import {Stage} from './stage';

const url = (p) => staticFile(p);

const Caption = ({text, style}) => {
  if (!text) return null;
  const st = {position: 'absolute', left: 0, width: 1080, textAlign: 'center', whiteSpace: 'nowrap', fontFamily: 'ShortCaption', fontSize: style.size, lineHeight: 1, letterSpacing: 2, top: style.baseline - style.size * style.ascent};
  const t = text.toUpperCase();
  return (
    <div style={{position: 'absolute', inset: 0, transform: 'skewX(-5deg)', transformOrigin: `50% ${style.baseline - style.size * .36}px`}}>
      <div style={{...st, color: '#120a14', WebkitTextStroke: `${style.outline * 2}px #120a14`, textShadow: '5px 7px 0 rgba(10,5,14,.85), 6px 10px 12px rgba(0,0,0,.5)'}}>{t}</div>
      <div style={{...st, color: '#fff'}}>{t}</div>
    </div>
  );
};

const Short = () => {
  const f = useCurrentFrame(); const ref = useRef(null); const stage = useRef(null); const first = useRef(false);
  const [boot] = useState(() => delayRender('loading the job', {timeoutInMilliseconds: 240000})); const [job, setJob] = useState(null);
  useEffect(() => {
    (async () => {
      const face = new FontFace('ShortCaption', `url(${staticFile('caption.woff2')})`); await face.load(); document.fonts.add(face);
      const j = await (await fetch(url('job.json'))).json();
      const s = new Stage(ref.current, url); await s.load(j); stage.current = s; setJob(j);
    })().catch((e) => cancelRender(e));
  }, []);
  // A layout effect, not a plain effect: the hold must exist before Remotion looks whether this frame is ready,
  // otherwise the previous picture is captured under the new caption.
  useLayoutEffect(() => {
    if (!job) return undefined;
    const h = delayRender('drawing frame ' + f, {timeoutInMilliseconds: 240000}); // the frame is only captured once this is released
    (async () => {
      await stage.current.frame(f);
      await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok))); // let the browser show the canvas
      continueRender(h); if (!first.current) { first.current = true; continueRender(boot); }
    })().catch((e) => cancelRender(e));
    return undefined;
  }, [f, job]);
  return (
    <AbsoluteFill style={{background: '#000'}}>
      <canvas ref={ref} width={1080} height={1920} style={{width: 1080, height: 1920}} />
      {job ? <Caption text={job.frames[f].cap} style={job.caption} /> : null}
    </AbsoluteFill>
  );
};

const meta = async () => {
  const job = await (await fetch(url('job.json'))).json();
  return {durationInFrames: job.frames.length, fps: job.fps, width: job.w, height: job.h};
};

registerRoot(() => <Composition id="short" component={Short} width={1080} height={1920} fps={30} durationInFrames={30} calculateMetadata={meta} />);
