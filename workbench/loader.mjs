import {Rayling} from './core.mjs';
export async function openPackage(bytes) {
  if(bytes.length>8000000 || new TextDecoder().decode(bytes.slice(0,4))!=='MLEX' || bytes[4]!==1) throw Error('Invalid package');
  const compressed=bytes.slice(37);
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',compressed));
  if(hash.some((v,i)=>v!==bytes[5+i])) throw Error('Checksum failed');
  const reader=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
  let chunks=[],length=0;
  while(true){const {value,done}=await reader.read();if(done)break;length+=value.length;if(length>8000000){await reader.cancel();throw Error('Oversized payload')}chunks.push(value)}
  const raw=new Uint8Array(await new Blob(chunks).arrayBuffer()), view=new DataView(raw.buffer);
  let at=4+view.getUint32(0,true);
  if(at>length) throw Error('Truncated manifest');
  const meta=JSON.parse(new TextDecoder().decode(raw.slice(4,at))), weights=Object.create(null);
  for(const [name,[shape,bits,group]] of Object.entries(meta.tensors)){
    let count=shape.reduce((a,b)=>a*b,1);
    if(![1,2].includes(shape.length)||shape.some(n=>!Number.isSafeInteger(n)||n<1)||count>1000000)throw Error('Invalid dimensions');
    const array=new Float32Array(count);
    if(bits===32 && group===0){for(let i=0;i<count;i++,at+=4)array[i]=view.getFloat32(at,true)}
    else{
      if(![4,8].includes(bits)||shape.length!==2||!Number.isInteger(group)||group<1||group>shape[0])throw Error('Invalid precision');
      const scales=[];
      for(let i=0;i<Math.ceil(shape[0]/group);i++,at+=2){
        const h=view.getUint16(at,true),e=(h>>10)&31,f=h&1023;
        scales.push(e===0?f*2**-24:(1+f/1024)*2**(e-15));
      }
      for(let i=0;i<count;i++){
        let q=bits===8?view.getInt8(at+i):(view.getUint8(at+(i>>1))>>(4*(i%2)))&15;
        if(bits===4&&q>=8)q-=16;
        array[i]=q*scales[Math.floor(i/(shape[1]*group))];
      }
      at+=Math.ceil(count*bits/8);
    }
    weights[name]=array;
  }
  if(at!==length||meta.architecture!=='rayling-wordparts-v1')throw Error('Unsupported package');
  return {model:new Rayling(meta,weights),meta};
}
