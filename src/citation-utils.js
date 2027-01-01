const STOP = new Set('the a an and or to of in on for with from is are was were be this that it its what how why when where book source sources meaning meanings stated given listed example examples according'.split(' '));

function words(text) {
  return String(text||'').toLowerCase().replace(/[^a-z0-9]+/g,' ').trim().split(/\s+/)
    .filter(word=>word.length>2&&!STOP.has(word)&&!/^\d+$/.test(word));
}

function sourceSupport(line, source) {
  const claim=new Set(words(line.replace(/\[Chunk\s+\d+\]/gi,'').replace(/\*|\|/g,' ')));
  const evidence=new Set(words(source.content));
  if(!claim.size)return 0;
  let hits=0;for(const word of claim)if(evidence.has(word))hits++;
  return hits/claim.size;
}

// List/table citations often drift to a neighboring chunk in long OCR passages.
// Align each enumerated claim to the supplied excerpt with the strongest lexical support.
export function alignEnumeratedCitations(answer, sources) {
  let valid=true;
  const lines=String(answer||'').split('\n').map(line=>{
    const isItem=/^\s*(?:\d+\s*[.)]|\|\s*\d+\s*\|)/.test(line);
    const citations=[...line.matchAll(/\[Chunk\s+(\d+)\]/gi)];
    if(!isItem||!citations.length)return line;
    const ranked=sources.map(source=>({source,score:sourceSupport(line,source)})).sort((a,b)=>b.score-a.score);
    if(!ranked.length||ranked[0].score<0.55){valid=false;return line;}
    const sourceId=String(ranked[0].source.id ?? ranked[0].source.chunkId);
    return line.replace(/(?:\s*\[Chunk\s+\d+\])+\s*$/i,` [Chunk ${sourceId}]`);
  });
  return {answer:lines.join('\n'),valid};
}
