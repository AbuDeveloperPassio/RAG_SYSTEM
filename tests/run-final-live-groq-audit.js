import fs from 'node:fs';
import { initializeRag, getSectionForChunk } from '../src/rag.js';

const endpoint = process.env.RAG_API_URL || 'http://localhost:3000/api/ask';
const fixture = JSON.parse(fs.readFileSync('tests/section-questions.json', 'utf8')).tests;
const chunks = new Map(JSON.parse(fs.readFileSync('extracted/Steps_to_Mastery_English_Grammar_chunks.json', 'utf8')).map(chunk => [Number(chunk.id), chunk]));
const selectedSections = [1,2,3,4,5,6,7,8,10,11,14,15,17,19,22,24,25,28,30,35];
const questions = selectedSections.map(section => ({section, question: fixture.find(item => item.section === section).question}));
questions.push({section:8,question:'Explain how the Simple Past and Past Continuous are used, according to Section 8.'});

await initializeRag();
const results=[];
let rateLimited=false;
for (const item of questions) {
  const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:item.question})});
  const data=await response.json().catch(()=>({error:'non-JSON response'}));
  const sourceIds=(data.sources||[]).map(source=>Number(source.chunkId));
  const sourceChecks=(data.sources||[]).map(source=>{
    const original=chunks.get(Number(source.chunkId));
    return {chunkId:source.chunkId,reportedPageStart:source.pageStart,reportedPageEnd:source.pageEnd,bookPageStart:original?.pageStart??null,bookPageEnd:original?.pageEnd??null,pageMatches:!!original&&original.pageStart===source.pageStart&&original.pageEnd===source.pageEnd,section:getSectionForChunk(source.chunkId),excerpt:source.excerpt};
  });
  const citations=[...String(data.answer||'').matchAll(/\[Chunk\s+(\d+)\]/g)].map(match=>Number(match[1]));
  results.push({section:item.section,question:item.question,httpStatus:response.status,cache:response.headers.get('x-answer-cache'),code:data.code||null,retryAfterSeconds:data.retryAfterSeconds||null,model:data.model||null,answer:data.answer||null,citations,citationsHaveSuppliedSources:citations.every(id=>sourceIds.includes(id)),sourceChecks,sectionHit:sourceChecks.some(source=>source.section===item.section)});
  if(response.status===429){rateLimited=true;break;}
}

const cacheCheckQuestion=questions[0].question;
let cacheCheck=null;
if(!rateLimited&&results.length===questions.length){
  const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:cacheCheckQuestion})});
  const data=await response.json().catch(()=>({}));
  cacheCheck={httpStatus:response.status,cache:response.headers.get('x-answer-cache'),citations:(data.answer?.match(/\[Chunk\s+\d+\]/g)||[]).length};
}
const report={provider:'configured live API (Groq expected)',endpoint,requestedQuestions:questions.length,successfulAnswers:results.filter(result=>result.httpStatus===200).length,rateLimited,sectionHits:results.filter(result=>result.sectionHit).length,citationSourceChecks:results.filter(result=>result.httpStatus===200&&result.citationsHaveSuppliedSources).length,pageChecks:results.reduce((count,result)=>count+result.sourceChecks.filter(source=>source.pageMatches).length,0),sourceRecords:results.reduce((count,result)=>count+result.sourceChecks.length,0),cacheCheck,results};
fs.writeFileSync('tests/final-live-groq-audit.json',JSON.stringify(report,null,2));
console.log(JSON.stringify({requestedQuestions:report.requestedQuestions,successfulAnswers:report.successfulAnswers,rateLimited:report.rateLimited,sectionHits:report.sectionHits,citationSourceChecks:report.citationSourceChecks,pageChecks:report.pageChecks,sourceRecords:report.sourceRecords,cacheCheck},null,2));
