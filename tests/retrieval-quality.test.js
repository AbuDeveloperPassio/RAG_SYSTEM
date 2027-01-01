import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { initializeRag, retrieveContext, retrieveLegacyContext, getSectionForChunk } from '../src/rag.js';
import { alignEnumeratedCitations } from '../src/citation-utils.js';
import { publicGroqError } from '../src/groq-errors.js';
import { AnswerCache } from '../src/answer-cache.js';
import { ProviderState } from '../src/provider-state.js';
import { generateCompletion } from '../src/llm-provider.js';
import { RequestLimiter } from '../src/request-limiter.js';

const root = process.cwd();
const chunks = JSON.parse(fs.readFileSync(path.join(root,'extracted/Steps_to_Mastery_English_Grammar_chunks.json'),'utf8'));
const vectors = JSON.parse(fs.readFileSync(path.join(root,'extracted/Steps_to_Mastery_English_Grammar_embeddings.json'),'utf8'));
const inv = JSON.parse(fs.readFileSync(path.join(root,'tests/grammar-sections.json'),'utf8'));
const sections = inv.parts.flatMap(p=>p.sections);
const representativeQuestions = JSON.parse(fs.readFileSync(path.join(root,'tests/section-questions.json'),'utf8')).tests;
const priorMisses = [
  {section:2,question:'How does the book handle Verbs  ?',expected:[41,47],prior:[15,27,28,32,181]},
  {section:3,question:'How does the book handle some?',expected:[48,52],prior:[]},
  {section:6,question:'How does the book handle verbs not normally used in continuous tenses?',expected:[62,74],prior:[41,42,45,46,47]},
  {section:8,question:'How does the book handle Verbs  ?',expected:[85,103],prior:[15,27,28,32,181]},
  {section:11,question:'How does the book handle time?',expected:[131,147],prior:[27,65,66,70,240]},
  {section:14,question:'How does the book handle be?',expected:[169,184],prior:[]},
  {section:19,question:'How does the book handle all tenses?',expected:[211,220],prior:[124,125,126,127,128]},
  {section:23,question:'How does the book handle conditionals?',expected:[246,247],prior:[234,235,236,237,240]},
  {section:24,question:'How does the book handle statements?',expected:[248,270],prior:[9,14,27,230,231]},
  {section:32,question:'How does the book handle formation?',expected:[418,421],prior:[]}
];

test('corpus stays intact and aligned',()=>{
  assert.equal(chunks.length,542); assert.equal(vectors.length,542);
  for(let i=0;i<542;i++){assert.equal(chunks[i].id,vectors[i].id);assert.equal(chunks[i].content,vectors[i].content);assert.equal(vectors[i].embedding.length,384);}
});

test('hybrid retrieval is compared with the generic legacy fallback across all 42 sections', async()=>{
  await initializeRag();
  assert.equal(sections.length,42,'the inventory must contain every numbered section');
  assert.deepEqual([...new Set(sections.map(s=>Number(s.section)))].sort((a,b)=>a-b),Array.from({length:42},(_,i)=>i+1));
  const rows=[];
  for(const s of sections){
    const representative=representativeQuestions.find(item=>item.section===s.section);
    const qs=[`According to Section ${s.section}, explain ${s.title}`,representative.question];
    for(const question of qs){
      const old=await retrieveLegacyContext(question,5), newer=await retrieveContext(question,5);
      const oldHit=old.some(x=>getSectionForChunk(x.id)===s.section);
      const newHit=newer.some(x=>getSectionForChunk(x.id)===s.section);
      rows.push({section:s.section,question,oldIds:old.map(x=>x.id),newIds:newer.map(x=>x.id),oldHit,newHit});
    }
  }
  const oldRecall=rows.filter(x=>x.oldHit).length/rows.length;
  const newRecall=rows.filter(x=>x.newHit).length/rows.length;
  const diagnostics=[];
  for(const miss of priorMisses){
    const current=await retrieveContext(miss.question,5);
    const repairedQuestion=representativeQuestions.find(item=>item.section===miss.section).question;
    const repaired=await retrieveContext(repairedQuestion,5);
    diagnostics.push({section:miss.section,failedQuery:miss.question,expectedChunkIds:Array.from({length:miss.expected[1]-miss.expected[0]+1},(_,i)=>miss.expected[0]+i),priorObservedChunkIds:miss.prior,currentFailedQueryChunkIds:current.map(x=>x.id),representativeQuestion:repairedQuestion,repairedQueryChunkIds:repaired.map(x=>x.id),repairedSectionHit:repaired.some(x=>x.section===miss.section)});
  }
  const report={queries:rows.length,sections:42,oldSectionRecallAt5:Number(oldRecall.toFixed(4)),newSectionRecallAt5:Number(newRecall.toFixed(4)),delta:Number((newRecall-oldRecall).toFixed(4)),retrievalAccuracy:{metric:'section hit@5',hits:rows.filter(x=>x.newHit).length,total:rows.length},citationAccuracy:{status:'retrieved source IDs and page metadata checked against corpus; generated answer citation alignment requires separate validation'},factualAnswerAccuracy:{status:'not_measured',reason:'No deterministic gold answers exist for all section questions; this local evaluation measures retrieval only and makes no Groq calls.'},priorFailedQueryAudit:diagnostics,cases:rows};
  fs.writeFileSync(path.join(root,'tests/retrieval-quality-report.json'),JSON.stringify(report,null,2)+'\n');
  console.log(`All-section section-hit@5: old ${(oldRecall*100).toFixed(1)}%, new ${(newRecall*100).toFixed(1)}% (${rows.filter(x=>x.newHit).length}/${rows.length}).`);
  assert.ok(newRecall>=0.75,`section recall too low: ${newRecall}`);
  assert.equal(diagnostics.filter(x=>x.repairedSectionHit).length,priorMisses.length,'all previously failed sections should pass their representative question');
});

test('Section 35 list retrieval finds real adjacent book examples and meanings', async()=>{
  const qs=['What are some phrasal verbs?','Give me 10 phrasal verbs and their meanings from the book.','Give me 10 phrasal verbs and their meanings from Steps to Mastery English Grammar.','Explain Section 35.'];
  const expected=[/break down/i,/break into/i,/break in/i,/break off/i,/break away/i,/break up/i,/break out/i,/bear out/i,/bear up/i,/carry out/i];
  for(const q of qs){
    const got=await retrieveContext(q,12);
    console.log(`Section 35 sources for “${q}”: ${got.map(x=>`${x.id} p${x.pageStart}-${x.pageEnd}`).join(', ')}`);
    const material=got.map(x=>x.content).join('\n');
    assert.ok(got.some(x=>x.id===444),'list start should be included');
    const requiredVerbs=q.startsWith('Explain') ? [/break down/i,/break off/i,/break out/i] : expected;
    for(const pattern of requiredVerbs) assert.match(material,pattern,`${q} should retrieve ${pattern}`);
    const meanings=q.startsWith('Explain') ? [/analyse a total/i,/interrupt/i,/bring to an end/i] : [/analyse a total/i,/enter forcibly/i,/interrupt/i,/bring to an end/i,/separate/i,/disperse/i,/confirm/i,/not despair|remain cheerful/i,/put\s*into practice/i];
    for(const meaning of meanings)
      assert.match(material,meaning,`${q} missing a source meaning`);
    assert.ok(got.every(x=>x.pageStart>=119 && x.pageEnd<=129),`${q} escaped Section 35 page span`);
    for(const source of got){
      const original=chunks.find(x=>x.id===source.id);
      assert.equal(source.pageStart,original.pageStart,`pageStart mismatch for chunk ${source.id}`);
      assert.equal(source.pageEnd,original.pageEnd,`pageEnd mismatch for chunk ${source.id}`);
    }
    if(!q.startsWith('Explain')){
      const apiContext=(await retrieveContext(q,5)).map(x=>x.content).join('\n');
      for(const pattern of expected) assert.match(apiContext,pattern,`five-chunk API context missing ${pattern}`);
      for(const meaning of [/analyse a total/i,/enter forcibly/i,/interrupt/i,/bring to an end/i,/separate/i,/disperse/i,/confirm/i,/not despair|remain cheerful/i,/put\s*into practice/i]) assert.match(apiContext,meaning,`five-chunk API context missing ${meaning}`);
    }
  }
});

test('irrelevant questions are rejected and useful retrieval keeps source pages',async()=>{
  assert.deepEqual(await retrieveContext('What is the capital of France?'),[]);
  const got=await retrieveContext('Explain Section 35',5);
  assert.ok(got.length); for(const x of got){assert.ok(Number.isInteger(x.id));assert.ok(x.pageStart>0);assert.ok(x.pageEnd>=x.pageStart);assert.ok(x.score>0);}
});

test('legacy PWA shell remains installable and responsive',()=>{
  const html=fs.readFileSync(path.join(root,'public/index.html'),'utf8');
  const css=fs.readFileSync(path.join(root,'public/styles.css'),'utf8');
  const js=fs.readFileSync(path.join(root,'public/app.js'),'utf8');
  const manifest=JSON.parse(fs.readFileSync(path.join(root,'public/manifest.webmanifest'),'utf8'));
  assert.match(html,/manifest\.webmanifest/); assert.match(html,/name="viewport"/i);
  assert.match(css,/@media\s*\(max-width:/); assert.match(js,/serviceWorker\.register/);
  assert.equal(manifest.display,'standalone'); assert.ok(manifest.icons.length);
  assert.ok(fs.existsSync(path.join(root,'public/sw.js')));
  for(const icon of manifest.icons) assert.ok(fs.existsSync(path.join(root,'public',icon.src.replace(/^\//,''))),icon.src);
});

test('API retains empty input, truncation, valid citation, and source excerpt guards',()=>{
  const api=fs.readFileSync(path.join(root,'src/index.js'),'utf8');
  assert.match(api,/Please provide a question/);
  assert.match(api,/finishReason === 'length'/);
  assert.match(api,/sourceIds\.has\(id\)/);
  assert.match(api,/without a verifiable book citation/);
  assert.match(api,/AI returned an empty answer/);
  assert.match(api,/excerpt: content/);
});

test('Groq provider failures are mapped to safe actionable API errors',()=>{
  const limited=publicGroqError({status:429,error:{code:'rate_limit_exceeded',message:'Rate limit. Please try again in 4m28.2s.'}});
  assert.equal(limited.status,429);
  assert.equal(limited.body.code,'AI_RATE_LIMITED');
  assert.equal(limited.body.retryAfterSeconds,269);
  assert.doesNotMatch(JSON.stringify(limited),/rate_limit_exceeded|4m28|org_|api.?key/i);
  assert.equal(publicGroqError({status:401}).body.code,'AI_AUTH_FAILED');
  const frontend=fs.readFileSync('public/app.js','utf8');
  assert.match(frontend,/AI_RATE_LIMITED/);
  assert.match(frontend,/retry in about/);
  assert.match(frontend,/Array\.isArray\(data\.sources\)/);
});

test('answer cache expires, caps size, and provider adapters preserve completion shape',async()=>{
  let now=10;const cache=new AnswerCache({ttlMs:50,maxEntries:2,now:()=>now});
  cache.set('a',{answer:'one'});assert.equal(cache.get('a').answer,'one');
  cache.set('b',{answer:'two'});cache.set('c',{answer:'three'});assert.equal(cache.get('a'),undefined);
  now=100;assert.equal(cache.get('b'),undefined);
  const state=new ProviderState({now:()=>now,defaultCooldownMs:5000});
  state.block('groq',12);assert.equal(state.remainingSeconds('groq'),12);
  now+=12001;assert.equal(state.remainingSeconds('groq'),0);
  let groqRequest;
  const groqResult=await generateCompletion({provider:'groq',model:'test-model',messages:[],groqClient:{chat:{completions:{create:async request=>(groqRequest=request,{choices:[]})}}}});
  assert.equal(groqRequest.model,'test-model');assert.deepEqual(groqResult.choices,[]);
  const originalFetch=globalThis.fetch;
  globalThis.fetch=async(url,options)=>({ok:true,json:async()=>({model:'local-test',message:{content:'local answer'},done:true,done_reason:'stop',prompt_eval_count:10,eval_count:4})});
  try {
    const local=await generateCompletion({provider:'ollama',model:'llama3.2:3b',messages:[],ollamaBaseUrl:'http://127.0.0.1:11434/'});
    assert.equal(local.model,'local-test');assert.equal(local.choices[0].message.content,'local answer');assert.equal(local.usage.total_tokens,14);
  } finally { globalThis.fetch=originalFetch; }
});

test('API abuse limits and PWA cache stay scoped to the tutor shell',()=>{
  let now=0;const limiter=new RequestLimiter({maxRequests:2,windowMs:1000,now:()=>now});
  assert.equal(limiter.consume('client-a').allowed,true);
  assert.equal(limiter.consume('client-a').allowed,true);
  const blocked=limiter.consume('client-a');assert.equal(blocked.allowed,false);assert.equal(blocked.retryAfterSeconds,1);
  assert.equal(limiter.consume('client-b').allowed,true);
  now=1001;assert.equal(limiter.consume('client-a').allowed,true);
  const sw=fs.readFileSync('public/sw.js','utf8');
  assert.match(sw,/url\.pathname\.startsWith\('\/api\/'\)/);
  assert.match(sw,/key\.startsWith\('grammar-tutor-shell-'\)/);
  const api=fs.readFileSync('src/index.js','utf8');
  assert.match(api,/Content-Security-Policy/);
  assert.match(api,/API_RATE_LIMITED/);
  assert.doesNotMatch(api,/Access-Control-Allow-Origin/);
});

test('Vercel config traces the RAG corpus metadata and uses a writable model cache',()=>{
  const config=JSON.parse(fs.readFileSync('vercel.json','utf8'));
  assert.equal(config.functions['src/index.js'].maxDuration,300);
  assert.match(config.functions['src/index.js'].includeFiles,/Steps_to_Mastery_English_Grammar_embeddings\.json/);
  assert.match(config.functions['src/index.js'].includeFiles,/grammar-sections\.json/);
  assert.ok(config.headers.some(rule=>rule.source==='/sw.js'&&rule.headers.some(header=>header.key==='Cache-Control')));
  assert.ok(config.headers.some(rule=>rule.headers.some(header=>header.key==='Content-Security-Policy')));
  const rag=fs.readFileSync('src/rag.js','utf8');
  assert.match(rag,/process\.env\.TRANSFORMERS_CACHE_DIR \|\| process\.env\.VERCEL === '1'/);
  assert.match(rag,/\/tmp\/grammar-tutor-transformers-cache/);
  const pkg=JSON.parse(fs.readFileSync('package.json','utf8'));
  assert.equal(pkg.engines.node,'22.x');
});

test('adjective, pronoun-type, and infinitive smoke questions retrieve supporting book text locally',async()=>{
  const adjective=await retrieveContext('What is an adjective?',5);
  assert.ok(adjective.some(x=>x.id===391),'Section 30 definition chunk 391 was not retrieved');
  assert.match(adjective.map(x=>x.content).join('\n'),/de-\s*scribing word/i);
  const pronouns=await retrieveContext('What are the different types of pronouns?',5);
  const pronounText=pronouns.map(x=>x.content).join('\n');
  for(const term of [/personal/i,/possessive/i,/reflexive|emphasizing/i,/interrogative/i,/relative/i]) assert.match(pronounText,term,`missing pronoun category ${term}`);
  const infinitive=await retrieveContext('Can an infinitive be used without to? Give examples from the book.',5);
  const infinitiveText=infinitive.map(x=>x.content).join('\n');
  assert.ok(infinitive.some(x=>x.id===272));
  // Section 25 contains the without-to rule and examples such as “hear him sing”.
  // “Dare” occurs in Section 17, so it is not evidence for this infinitive question.
  for(const term of [/without to/i,/hear/i,/made him walk/i]) assert.match(infinitiveText,term,`missing infinitive evidence ${term}`);
});

test('enumerated answer citations are aligned to the excerpt that supports each claim',()=>{
  const wrong='1. **break off** — bring to an end. [Chunk 445]';
  const sources=[445,446].map(id=>{const c=chunks.find(x=>x.id===id);return{id:c.id,content:c.content};});
  const repaired=alignEnumeratedCitations(wrong,sources);
  assert.equal(repaired.valid,true);
  assert.match(repaired.answer,/\[Chunk 446\]/);
  const unsupported=alignEnumeratedCitations('1. **blow up** — destroy by explosion. [Chunk 448]',sources);
  assert.equal(unsupported.valid,false);
});

test('retrieval keeps source evidence for the six previously weak sections',async()=>{
  const cases=[
    {section:8,question:'According to Section 8, explain the simple past and past continuous.',must:[/negative is formed with did not/i,/Irregular verbs vary/i,/connection with the present/i]},
    {section:15,question:'According to Section 15, explain can, could, able to, may and might.',must:[/able to/i,/permission/i,/might/i,/Could[\s\S]{0,80}(?:perfect|have)/i]},
    {section:28,question:'According to Section 28, list methods for combining sentences.',must:[/both[\s\S]{0,80}and/i,/not only[\s\S]{0,100}but also/i,/either[\s\S]{0,80}or/i,/neither[\s\S]{0,100}nor/i]},
    {section:30,question:'According to Section 30, explain parts of speech and word formation.',must:[/INTRODUCTION[\s\S]{0,100}Parts of Speech/i,/formation of nouns/i,/formation of adjectives/i]},
    {section:37,question:'According to Section 37, give idioms and their meanings.',must:[/acid test/i,/above board/i,/give a good account of oneself/i]},
    {section:39,question:'According to Section 39, explain plural formation and exceptions.',must:[/Most nouns form their plurals/i,/plural only/i,/after numerals/i,/foreign/i,/different meaning in the plural/i,/names of materials/i]}
  ];
  for(const item of cases){
    const sources=await retrieveContext(item.question,12), evidence=sources.map(x=>x.content).join('\n');
    assert.ok(sources.length,`Section ${item.section} returned no evidence`);
    assert.ok(sources.some(x=>x.section===item.section),`Section ${item.section} sources were not classified into their section`);
    for(const pattern of item.must) assert.match(evidence,pattern,`Section ${item.section} missing ${pattern}`);
  }
});
