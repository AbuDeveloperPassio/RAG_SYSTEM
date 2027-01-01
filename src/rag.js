import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { env, pipeline } from '@huggingface/transformers';

// Vercel's Node runtime sets cwd to the function bundle root. The source-relative
// fallback keeps direct local execution reliable when launched from elsewhere.
const moduleRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const root = process.env.VERCEL === '1' || process.env.VERCEL_ENV
  ? process.cwd()
  : moduleRoot;
const embeddingsPath = path.join(root, 'extracted', 'Steps_to_Mastery_English_Grammar_embeddings.json');
const inventoryPath = path.join(root, 'tests', 'grammar-sections.json');
const chunkOffsetsPath = path.join(root, 'extracted', 'Steps_to_Mastery_English_Grammar_chunks.json');
const extractedTextPath = path.join(root, 'extracted', 'Steps_to_Mastery_English_Grammar.txt');
const cleanedTextPath = path.join(root, 'extracted', 'Steps_to_Mastery_English_Grammar_cleaned.txt');
const MODEL = 'Xenova/all-MiniLM-L6-v2';
let chunks = [], sections = [], embedder, indexed = [];

const STOP = new Set(('the a an and or to of in on for with from is are was were be this that it its ' +
  'what how why when where explain tell give me according book section some examples example list').split(/\s+/));
function terms(s) {
  return String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().split(/\s+/).filter(Boolean)
    .map(w => /^compar(?:e|ed|ing|ison)$/.test(w) ? 'compare' : w.length > 5 && w.endsWith('ing') ? w.slice(0, -3) : w.length > 4 && w.endsWith('ies') ? w.slice(0, -3) + 'y' : w.length > 3 && w.endsWith('s') ? w.slice(0, -1) : w);
}
function cosine(a, b) { let n = 0; for (let i = 0; i < a.length; i++) n += a[i] * b[i]; return n; }
function sectionTokens(s) { return new Set(terms(`${s.title} ${(s.subtopics || []).join(' ')}`).filter(t => t.length > 2 && !STOP.has(t))); }
function overlapScore(q, tokens) { const qs = new Set(terms(q).filter(t => t.length > 2 && !STOP.has(t))); if (!qs.size) return 0; let n = 0; for (const w of qs) if (tokens.has(w)) n++; return n / qs.size; }

function buildSectionMap() {
  // Boundary evidence combines explicit numbered headings with title agreement,
  // then carries the inferred section through consecutive chunks until the next anchor.
  const anchors = [];
  for (let ci=0; ci<chunks.length; ci++) {
    const c=chunks[ci];
    const text = c.content || '';
    const numbered = [...text.matchAll(/\bSECTION\s*(\d{1,2})\b/gi)].map(m => Number(m[1]));
    for (const s of sections) {
      if (!numbered.includes(s.section)) continue;
      const nearText = chunks.slice(ci,ci+3).map(x=>x.content||'').join(' ');
      const score = overlapScore(s.title, new Set(terms(nearText)));
      if (s.section === 1) {
        // Section 1 starts inside an OCR-overlap chunk after the foreword.
        // The heading is not at the beginning of the chunk, so the old
        // firstBody check missed it and left every Section 1 chunk unassigned.
        const sectionOneHeading = /\bSECTION\s*1\b[\s\S]{0,180}\(\s*A\s*\)\s*COUNTABLES?\s+AND\s+UNCOUNTABLES?\b/i.test(text);
        if (score >= 0.16 && sectionOneHeading) {
          const marker = new RegExp('\\bSECTION\\s*' + s.section + '\\b', 'i').exec(text);
          const markerAtEnd = marker && marker.index > text.length * 0.62;
          anchors.push({ id: markerAtEnd ? c.id + 1 : c.id, section: 1 });
        }
        continue;
      }
      // Avoid OCR false positives from body text such as “section 34” alone.
      if (score >= 0.16 || /\b(?:section|chapter)\s*\d+\s*[:.\-]/i.test(text)) {
        const marker = new RegExp(`\\bSECTION\\s*${s.section}\\b`, 'i').exec(text);
        const afterMarker=marker?text.slice(marker.index+marker[0].length):'';
        const trailingHeading=overlapScore(s.title,new Set(terms(afterMarker)))>=0.5;
        const markerAtEnd = marker && marker.index > text.length * 0.62 && !trailingHeading;
        anchors.push({ id: markerAtEnd ? c.id + 1 : c.id, section: s.section });
      }
    }
  }
  const first=sections.find(s=>s.section===1);
  const firstBody=chunks.find(c=>/^\s*\(A\)\s+/i.test(c.content||'') && overlapScore(first.title,new Set(terms(c.content)))>=0.25);
  if(firstBody) anchors.push({id:firstBody.id,section:1});
  anchors.sort((a,b) => a.id - b.id);
  const unique = [];
  for (const a of anchors) if (!unique.some(x => x.id === a.id && x.section === a.section)) unique.push(a);
  const map = new Map();
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    let active = null;
    for (const a of unique) { if (a.id > c.id) break; active = a.section; }
    if (active) map.set(c.id, active);
  }
  // A topic heading or list can begin in the chunk immediately before its numbered
  // heading. Extend the preceding chunk when its language matches the section title.
  for (let i = 1; i < chunks.length; i++) {
    const next = map.get(chunks[i].id);
    if (!next) continue;
    const descriptor = sections.find(s => s.section === next)?.title || '';
    for (let back = 1; back <= 2 && i - back >= 0; back++) {
      const prev = chunks[i-back];
      const titleWord = terms(descriptor).find(word => word.length > 3 && prev.content.toLowerCase().includes(word));
      const titleAt = titleWord ? prev.content.toLowerCase().indexOf(titleWord) / Math.max(1, prev.content.length) : 0;
      if (overlapScore(descriptor, new Set(terms(prev.content))) >= 0.35 && (!titleWord || titleAt < 0.62)) {
        for (let j=i-back; j<i; j++) map.set(chunks[j].id, next);
      }
    }
  }
  return map;
}


function buildPdfPageMap(offsetChunks, extractedText, cleanedText) {
  const tokens = [...cleanedText.matchAll(/\S+/g)];
  const pageMarkers = [...extractedText.matchAll(/--- PAGE (\d+) ---/g)];
  if (!tokens.length || !pageMarkers.length) {
    throw new Error('The OCR page markers or cleaned grammar text are missing.');
  }

  const pageByToken = new Array(tokens.length);
  let tokenCursor = 0;
  for (let pageIndex = 0; pageIndex < pageMarkers.length; pageIndex++) {
    const marker = pageMarkers[pageIndex];
    const bodyStart = marker.index + marker[0].length;
    const bodyEnd = pageIndex + 1 < pageMarkers.length
      ? pageMarkers[pageIndex + 1].index
      : extractedText.length;
    const pageNumber = Number(marker[1]);

    for (const pageToken of extractedText.slice(bodyStart, bodyEnd).matchAll(/\S+/g)) {
      const cleanToken = tokens[tokenCursor];
      if (!cleanToken || cleanToken[0] !== pageToken[0]) {
        throw new Error('OCR page text does not align with cleaned text at PDF page ' + pageNumber + '.');
      }
      pageByToken[tokenCursor++] = pageNumber;
    }
  }
  if (tokenCursor !== tokens.length || pageByToken.some(page => !Number.isInteger(page))) {
    throw new Error('OCR page text and cleaned grammar text have different token sequences.');
  }

  const firstTokenAfter = offset => {
    let low = 0, high = tokens.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (tokens[middle].index + tokens[middle][0].length <= offset) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  const firstTokenAtOrAfter = offset => {
    let low = 0, high = tokens.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (tokens[middle].index < offset) low = middle + 1;
      else high = middle;
    }
    return low;
  };

  const pageMap = new Map();
  for (const chunk of offsetChunks) {
    if (!Number.isInteger(chunk.id) || !Number.isInteger(chunk.start) ||
        !Number.isInteger(chunk.end) || chunk.end <= chunk.start) {
      throw new Error('A corpus chunk has invalid source offsets.');
    }
    const first = firstTokenAfter(chunk.start);
    const last = firstTokenAtOrAfter(chunk.end) - 1;
    if (first >= tokens.length || last < first) {
      throw new Error('Could not map corpus chunk ' + chunk.id + ' to a source PDF page.');
    }
    pageMap.set(chunk.id, {
      pageStart: pageByToken[first],
      pageEnd: pageByToken[last]
    });
  }
  return pageMap;
}

export async function initializeRag() {
  // Vercel's deployment filesystem is read-only. Keep the Transformers.js
  // download cache in its writable scratch directory instead of node_modules.
  if (process.env.TRANSFORMERS_CACHE_DIR || process.env.VERCEL === '1' || process.env.VERCEL_ENV) {
    env.cacheDir = process.env.TRANSFORMERS_CACHE_DIR || '/tmp/grammar-tutor-transformers-cache';
  }
  let loadedChunks = JSON.parse(await readFile(embeddingsPath, 'utf8'));
  const inventory = JSON.parse(await readFile(inventoryPath, 'utf8'));
  sections = inventory.parts.flatMap(p => p.sections);
  if (!Array.isArray(loadedChunks) || ![542, 864].includes(loadedChunks.length) || sections.length !== 42) {
    throw new Error('Unexpected corpus or section inventory.');
  }

  const needsPageMetadata = loadedChunks.some(c =>
    !Number.isInteger(c.pageStart) || !Number.isInteger(c.pageEnd)
  );
  if (needsPageMetadata) {
    const offsetChunks = JSON.parse(await readFile(chunkOffsetsPath, 'utf8'));
    if (!Array.isArray(offsetChunks) || offsetChunks.length !== loadedChunks.length ||
        offsetChunks.some((c, index) =>
          c.id !== loadedChunks[index]?.id || c.content !== loadedChunks[index]?.content
        )) {
      throw new Error('Chunk offsets do not align with the embedding corpus.');
    }
    const [extractedText, cleanedText] = await Promise.all([
      readFile(extractedTextPath, 'utf8'),
      readFile(cleanedTextPath, 'utf8')
    ]);
    const pageMap = buildPdfPageMap(offsetChunks, extractedText, cleanedText);
    loadedChunks = loadedChunks.map(c => ({
      ...c,
      pageStart: Number.isInteger(c.pageStart) ? c.pageStart : pageMap.get(c.id)?.pageStart,
      pageEnd: Number.isInteger(c.pageEnd) ? c.pageEnd : pageMap.get(c.id)?.pageEnd
    }));
  }

  const uniqueIds = new Set(loadedChunks.map(c => c.id));
  const validRows = loadedChunks.every(c =>
    Number.isInteger(c.id) &&
    typeof c.content === 'string' &&
    c.content.trim().length > 0 &&
    Array.isArray(c.embedding) &&
    c.embedding.length === 384 &&
    Number.isInteger(c.pageStart) &&
    Number.isInteger(c.pageEnd) &&
    c.pageStart > 0 &&
    c.pageEnd >= c.pageStart
  );
  if (!validRows || uniqueIds.size !== loadedChunks.length) {
    throw new Error('The corpus has invalid embeddings, duplicate IDs, or missing source-page metadata.');
  }
  chunks = loadedChunks;
  const sectionMap = buildSectionMap();
  indexed = chunks.map(c => ({ ...c, section: sectionMap.get(c.id) ?? null, terms: terms(c.content), termSet: new Set(terms(c.content)) }));
  embedder = await pipeline('feature-extraction', MODEL);
  console.log(`RAG ready: ${chunks.length} existing embeddings; ${sections.length} section descriptors; source PDF pages verified.`);
}

export function identifySection(question) {
  const number = question.match(/\bsection\s*(\d{1,2})\b/i);
  if (number) return sections.find(s => s.section === Number(number[1])) || null;
  const q = new Set(terms(question).filter(t => !STOP.has(t)));
  const normalizedTerms=terms(question);
  const normalizedQuestion = ` ${normalizedTerms.join(' ')} `;

  // Prefer explicit topic phrases from the section titles and subtopics.
  // This is important for two-word topics such as "definite article".
  let explicitLeader = null, explicitLength = 0;
  for (const s of sections) {
    const labels = [s.title, ...(s.subtopics || [])];
    for (const label of labels) {
      const phrase = terms(label);
      for (let length = phrase.length; length >= 2; length--) {
        for (let start = 0; start + length <= phrase.length; start++) {
          const candidate = phrase.slice(start, start + length);
          if (normalizedQuestion.includes(` ${candidate.join(' ')} `) && length > explicitLength) {
            explicitLeader = s;
            explicitLength = length;
          }
        }
      }
    }
  }
  if (explicitLeader) return explicitLeader;
  let best=null, bestScore=0;
  let phraseLeader=null, phraseRate=0;
  for (const s of sections) {
    const titleTerms = terms(s.title).filter(t => !STOP.has(t));
    const descriptor=sectionTokens(s);
    const titleHits=titleTerms.filter(t=>q.has(t)).length;
    const descriptorHits=[...q].filter(t=>descriptor.has(t)).length;
    let phraseHits=0;
    for(let i=0;i<titleTerms.length-1;i++) if(normalizedQuestion.includes(` ${titleTerms[i]} ${titleTerms[i+1]} `)) phraseHits++;
    const titleCoverage=titleHits/Math.max(1,titleTerms.length);
    const descriptorCoverage=descriptorHits/Math.max(1,Math.min(q.size,descriptor.size));
    const phraseCoverage=phraseHits/Math.max(1,titleTerms.length-1);
    const score=.4*titleCoverage+.4*descriptorCoverage+.2*phraseCoverage;
    if(phraseCoverage>phraseRate){phraseLeader=s;phraseRate=phraseCoverage;}
    if(score>bestScore){best=s;bestScore=score;}
  }
  if(phraseLeader&&phraseRate>=1/3) return phraseLeader;
  return bestScore >= 0.25 ? best : null;
}

function bm25(question, docs) {
  const q = [...new Set(terms(question).filter(t => !STOP.has(t)))];
  const avg = docs.reduce((a,d)=>a+d.terms.length,0) / docs.length;
  const df = new Map(); for (const w of q) df.set(w, docs.reduce((n,d)=>n + (d.termSet.has(w)?1:0),0));
  return docs.map(d => {
    let score=0; for (const w of q) { const tf=d.terms.filter(x=>x===w).length; if (!tf) continue;
      const idf=Math.log(1+(docs.length-(df.get(w)||0)+0.5)/((df.get(w)||0)+0.5));
      score += idf * tf*2.2/(tf+1.2*(0.25+0.75*d.terms.length/Math.max(1,avg)));
    } return score;
  });
}


function countPhrase(tokens, phrase) {
  if (!phrase.length || phrase.length > tokens.length) return 0;
  let count = 0;
  for (let i = 0; i <= tokens.length - phrase.length; i++) {
    let matches = true;
    for (let j = 0; j < phrase.length; j++) {
      if (tokens[i + j] !== phrase[j]) { matches = false; break; }
    }
    if (matches) count++;
  }
  return count;
}

function requestedSubtopicWindows(question, target, maxDocs) {
  if (!target?.subtopics?.length) return [];
  const queryTokens = terms(question);
  const topicRecords = target.subtopics
    .map(label => ({ label, tokens: terms(label) }))
    .filter(topic => topic.tokens.length >= 2);

  let matchedTopics = topicRecords.filter(topic => countPhrase(queryTokens, topic.tokens) > 0);
  // Do not treat "present perfect" as a separate request when it appears only
  // inside "present perfect continuous". Keep it when the question mentions
  // both phrases independently.
  matchedTopics = matchedTopics.filter(topic => !matchedTopics.some(longer =>
    longer.tokens.length > topic.tokens.length &&
    topic.tokens.every((token, index) => longer.tokens[index] === token) &&
    countPhrase(queryTokens, topic.tokens) === countPhrase(queryTokens, longer.tokens)
  ));
  if (!matchedTopics.length) return [];

  const sectionDocs = indexed.filter(doc => doc.section === target.section).sort((a, b) => a.id - b.id);
  const anchors = topicRecords.map(topic => {
    const first = sectionDocs.find(doc => countPhrase(doc.terms, topic.tokens) > 0);
    return first ? { label: topic.label, id: first.id } : null;
  }).filter(Boolean).sort((a, b) => a.id - b.id);

  return matchedTopics.map(topic => {
    const anchor = anchors.find(item => item.label === topic.label);
    if (!anchor) return null;
    const nextAnchor = anchors.find(item => item.id > anchor.id);
    const end = Math.min(
      nextAnchor?.id ?? anchor.id + maxDocs,
      anchor.id + maxDocs
    );
    return { label: topic.label, start: anchor.id, end };
  }).filter(Boolean).sort((a, b) => a.start - b.start);
}

function intentCoverage(question, content) {
  const q = question.toLowerCase(), c = content.toLowerCase();
  const signals = [/\bdefinition|define|what is\b/.test(q) && /\b(?:is|are|means|defined|called)\b/.test(c),
    /\bcompare|difference|versus|\bvs\b/.test(q) && /\b(?:whereas|while|but|unlike|different|compared)\b/.test(c),
    /\bexample|such as|for instance\b/.test(q) && /[“"']/.test(c),
    /\blist|all|complete|10|ten|types|kinds|rules\b/.test(q) && /(?:\(\w\)|\bfirst\b|\bsecond\b|[:,;=])/.test(c)];
  return signals.some(Boolean) ? signals.filter(Boolean).length / signals.length : 0;
}

export async function retrieveContext(question, limit = 5) {
  if (!embedder || !indexed.length) throw new Error('RAG has not been initialized.');
  const q = String(question || '').trim(); if (!q) return [];
  const [v] = (await embedder([q], { pooling:'mean', normalize:true })).tolist();
  const key = bm25(q, indexed), maxKey = Math.max(1, ...key);
  let target = identifySection(q);
  const isBroadCategory=/\b(?:types|kinds|different|categories|classification|all forms)\b/i.test(q);
  const isDefinitionQuestion=!isBroadCategory && /\b(?:define|definition of|what is (?:a|an|the))\b/i.test(q) && !/\b(?:difference|between|forms?|types?|kinds?)\b/i.test(q);
  const partOfSpeech=new Set(['noun','verb','adjective','adverb','pronoun','preposition','conjunction','article']);
  if(isDefinitionQuestion && terms(q).some(t=>partOfSpeech.has(t))){
    target=sections.find(s=>/parts of speech/i.test(s.title)) || target;
  }
  const relatedSections=new Set();
  const relatedPriority=new Map();
  if(isBroadCategory){
    const qTerms=[...new Set(terms(q).filter(t=>t.length>2&&!STOP.has(t)&&!['type','kind','different','category','classification','form'].includes(t)))];
    const sectionTerms=sections.map(s=>({section:s.section,tokens:sectionTokens(s)}));
    const qualified=(section,token)=>indexed.filter(d=>d.section===section).sort((a,b)=>a.id-b.id).slice(0,3).some(d=>{
      const re=new RegExp(`\\b([a-z]+)\\s+${token}s?\\b`,'gi');
      return [...d.content.matchAll(re)].some(m=>!STOP.has(terms(m[1])[0])&&!['noun','thing','word','other'].includes(terms(m[1])[0]));
    });
    const shared=qTerms.filter(token=>sectionTerms.filter(s=>s.tokens.has(token)).length>=2);
    if(shared.length){
      for(const s of sectionTerms) if(shared.some(token=>s.tokens.has(token)||qualified(s.section,token))){
        relatedSections.add(s.section);
        const record=sections.find(item=>item.section===s.section);
        const inTitle=shared.some(token=>new Set(terms(record.title)).has(token));
        const inSubtopics=shared.some(token=>new Set(terms((record.subtopics||[]).join(' '))).has(token));
        const inQualified=shared.some(token=>qualified(s.section,token));
        relatedPriority.set(s.section,inTitle?1:inQualified?.82:inSubtopics?.62:0);
      }
      // An exact section/topic match outranks broad word overlap.
      // For example, "parts of speech" should stay in Section 30 rather than
      // expanding into Section 24 merely because it also contains "speech". 
      if(relatedSections.size>1 && !target) target=null;
    }
  }
  let candidates = indexed.map((d,i) => {
    const semantic = cosine(v,d.embedding), keyword = key[i]/maxKey;
    const descriptor = target ? `${target.title} ${(target.subtopics || []).join(' ')}` : '';
    const textualMeta = target ? overlapScore(descriptor, d.termSet) : 0;
    const relatedDirect=relatedSections.has(d.section)&&sections.find(s=>s.section===d.section)&&terms(`${sections.find(s=>s.section===d.section).title} ${(sections.find(s=>s.section===d.section).subtopics||[]).join(' ')}`).some(t=>terms(q).includes(t));
    const metadata = target ? (d.section === target.section ? 1 : Math.min(.78, textualMeta)) : relatedSections.has(d.section) ? (relatedDirect?.9:.72) : .12;
    const listIntent = /\b(list|all|complete|10|ten|some|types|kinds|rules|examples)\b/i.test(q);
    const listEvidence = listIntent && /\b[a-z]+(?:\s+[a-z]+)?\s*(?:=|:-)\s*[^\n]{2,}/i.test(d.content) ? 1 : 0;
    const definitionEvidence=isDefinitionQuestion && terms(q).some(t=>d.termSet.has(t)) && /\b(?:defined|definition|called|means)\b/i.test(d.content) ? 1 : 0;
    // Reciprocal-rank evidence + deterministic query-conditioned reranking.
    const score = .35*semantic + .20*keyword + .13*metadata + .02*intentCoverage(q,d.content) + .30*listEvidence + .18*definitionEvidence;
    return { d, semantic, keyword, metadata, listEvidence, definitionEvidence, score };
  }).sort((a,b)=>b.score-a.score);
  if (target) candidates = candidates.filter(x => x.d.section === target.section);
  const top = candidates[0];
  // Conservative rejection: do not answer from weak lexical and semantic matches.
  if (!top || (!target && !relatedSections.size && top.semantic < .32) || (top.score < .18 && !target && !relatedSections.size)) return [];
  const chosen = [];
  const requestedLimit=Math.max(1,Number(limit)||5);
  const max = Math.min(12,Math.max(requestedLimit,relatedSections.size>1?relatedSections.size:0));

  // If the learner explicitly names one or more book subtopics, retrieve from
  // the corresponding topic spans rather than another topic in the same section.
  const topicWindows = target ? requestedSubtopicWindows(q, target, max) : [];
  if (topicWindows.length) {
    const candidateById = new Map(candidates.map(item => [item.d.id, item]));
    const perWindow = topicWindows.length > 1 ? Math.max(2, Math.floor(max / topicWindows.length)) : max;
    const selected = [];
    for (const window of topicWindows) {
      const docs = indexed
        .filter(doc => doc.section === target.section && doc.id >= window.start && doc.id < window.end)
        .sort((a, b) => a.id - b.id)
        .slice(0, perWindow);
      for (const doc of docs) {
        if (selected.some(item => item.d.id === doc.id)) continue;
        selected.push(candidateById.get(doc.id) || {
          d: doc, semantic: 0, keyword: 0, metadata: 1, listEvidence: 0,
          definitionEvidence: 0, score: top.score
        });
      }
    }
    if (selected.length) {
      return selected.sort((a, b) => a.d.id - b.d.id).map(x => ({
        id: x.d.id, content: x.d.content, pageStart: x.d.pageStart,
        pageEnd: x.d.pageEnd, section: x.d.section, score: x.score,
        semantic: x.semantic, keyword: x.keyword, metadata: x.metadata
      }));
    }
  }

  // Section 30's introduction explains parts of speech across consecutive
  // chunks. Keep that opening passage together instead of picking scattered
  // semantically similar chunks from later word-formation material.
  if (target?.section === 30 && /\\bparts?\\s+of\\s+speech\\b/i.test(q)) {
    const sectionStart = indexed.find(doc =>
      doc.section === 30 && /\\bSECTION\\s*30\\b/i.test(doc.content)
    );
    if (sectionStart) {
      return indexed
        .filter(doc => doc.section === 30 && doc.id >= sectionStart.id)
        .sort((a, b) => a.id - b.id)
        .slice(0, max)
        .map(doc => ({
          id: doc.id, content: doc.content, pageStart: doc.pageStart,
          pageEnd: doc.pageEnd, section: doc.section, score: 1,
          semantic: 1, keyword: 1, metadata: 1
        }));
    }
  }

  if(relatedSections.size>1){
    const representatives=[...relatedSections].map(section=>{
      const record=sections.find(item=>item.section===section);
      const descriptorTerms=new Set(terms(`${record.title} ${(record.subtopics||[]).join(' ')}`));
      return candidates.filter(x=>x.d.section===section && [...terms(q)].some(token=>x.d.termSet.has(token)||descriptorTerms.has(token)))
        .sort((a,b)=>{
          const ae=overlapScore(`${record.title} ${(record.subtopics||[]).join(' ')}`,a.d.termSet);
          const be=overlapScore(`${record.title} ${(record.subtopics||[]).join(' ')}`,b.d.termSet);
          return (.65*b.score+.35*be)-(.65*a.score+.35*ae);
        })[0];
    }).filter(Boolean).sort((a,b)=>(relatedPriority.get(b.d.section)||0)-(relatedPriority.get(a.d.section)||0)||b.score-a.score);
    for(const item of representatives){if(chosen.length>=max)break;if(item.semantic>=.15||item.keyword>=.1)chosen.push(item);}
  }
  const completeList = /\b(list|all|complete|10|ten|some|types|kinds|rules|examples)\b/i.test(q);
  if (target && completeList && top.d.section === target.section) {
    // Seed the best list/heading hit with a short, section-checked continuation window.
    const lead = candidates.filter(x=>x.listEvidence && x.d.section===target.section && x.d.id<=top.d.id && top.d.id-x.d.id<=5).sort((a,b)=>a.d.id-b.d.id)[0];
    const startId=lead?.d.id ?? top.d.id;
    for (let id=startId; id<=startId+4 && chosen.length<max; id++) {
      const d=indexed.find(item=>item.id===id);
      if (d?.section===target.section) chosen.push({d,semantic:cosine(v,d.embedding),keyword:0,metadata:1,listEvidence:0,score:top.score});
    }
  }
  for (const x of candidates) {
    const sameSection = target ? x.d.section === target.section : top.d.section != null && x.d.section === top.d.section;
    const adjacent = chosen.some(y => Math.abs(y.d.id-x.d.id)===1 && y.d.section===x.d.section);
    const threshold = x.score >= top.score*.57 && (x.semantic >= .16 || x.keyword >= .12 || x.listEvidence);
    if (!chosen.length || (chosen.length < max && threshold && (target ? sameSection : (sameSection || x.score >= top.score*.82)))) {
      if (!chosen.some(y=>y.d.id===x.d.id)) chosen.push(x);
    }
    if (chosen.length < max && adjacent && sameSection && x.score >= top.score*.30 && !chosen.some(y=>y.d.id===x.d.id)) chosen.push(x);
    if (chosen.length >= max) break;
  }
  // List/continuation requests need nearby chunks from the identified section;
  // select only when the neighboring chunk is section-consistent and not boundary noise.
  if (target && /\b(list|all|complete|rules|examples|10|ten|explain|section)\b/i.test(q)) {
    const seed = chosen.filter(x=>x.d.section===target.section);
    for (const x of [...seed]) for (const id of [x.d.id-1,x.d.id+1]) {
      const neighbor=indexed.find(d=>d.id===id); if (neighbor?.section===target.section && !chosen.some(y=>y.d.id===id) && chosen.length<max)
        chosen.push({d:neighbor,semantic:cosine(v,neighbor.embedding),keyword:0,metadata:1,score:x.score*.72});
    }
  }
  return chosen.sort((a,b)=>a.d.id-b.d.id).map(x=>({id:x.d.id,content:x.d.content,pageStart:x.d.pageStart,pageEnd:x.d.pageEnd,section:x.d.section,score:x.score,semantic:x.semantic,keyword:x.keyword,metadata:x.metadata}));
}

// Exposed for local evaluation only: reproduces the prior generic fallback blend.
export async function retrieveLegacyContext(question, limit=5) {
  if (!embedder || !indexed.length) throw new Error('RAG has not been initialized.');
  const [v]=(await embedder([question],{pooling:'mean',normalize:true})).tolist();
  const queryTerms=[...new Set(terms(question).filter(t=>t.length>2&&!STOP.has(t)))];
  const oldTopics=[['noun',/\bnouns?\b/i],['adjective',/\badjectives?\b/i],['verb',/\bverbs?\b/i],['adverb',/\badverbs?\b/i],['pronoun',/\bpronouns?\b/i],['article',/\barticles?\b/i],['preposition',/\bprepositions?\b/i],['conjunction',/\bconjunctions?\b/i]];
  const oldTopic=(content)=>{
    const topic=oldTopics.find(([,re])=>re.test(question)); if(!topic)return 0;
    const [name]=topic, text=content.toLowerCase().replace(/\s+/g,' ');
    if(/\bformation\b|\bformed\b|\bforming\b|\bform\b/i.test(question)){
      if(new RegExp('\\b'+name+'s?\\s+(?:are|may be)\\s+formed','i').test(text))return 1;
      if(new RegExp('formation\\s+of\\s+'+name+'s?','i').test(text))return .7; return 0;
    }
    if(name==='pronoun'&&/pronoun\s+is\s+used\s+instead\s+of\s+a\s+noun/i.test(text))return 1;
    if(new RegExp('\\b'+name+'s?\\b.{0,70}\\b(?:is|are|means|called|used to describe|describes)\\b','i').test(text))return .65;
    return .05;
  };
  return indexed.map(d=>({d,semantic:cosine(v,d.embedding),keyword:queryTerms.length?queryTerms.filter(t=>d.termSet.has(t)).length/queryTerms.length:0}))
    .map(x=>({...x,score:.45*x.semantic+.25*x.keyword+.30*oldTopic(x.d.content)}))
    .sort((a,b)=>b.score-a.score).slice(0,limit)
    .map(x=>({id:x.d.id,content:x.d.content,pageStart:x.d.pageStart,pageEnd:x.d.pageEnd,score:x.score,semantic:x.semantic,keyword:x.keyword}));
}

export function getSectionForChunk(id) { return indexed.find(c=>c.id===Number(id))?.section ?? null; }
