import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const dataPath = path.join(here, 'grammar-tests.json');
const data = JSON.parse(fs.readFileSync(dataPath, 'utf8'));
const apiUrl = process.env.RAG_API_URL || data.apiUrl;

const results = [];
for (const test of data.tests) {
  const checks = [];
  let payload;

  try {
    const response = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: test.question })
    });

    checks.push({ name: 'HTTP 200', pass: response.status === 200, detail: String(response.status) });
    payload = await response.json();

    const answer = typeof payload.answer === 'string' ? payload.answer : '';
    const sources = Array.isArray(payload.sources) ? payload.sources : [];
    const sourceIds = new Set(sources.map(source => Number(source.chunkId)));

    checks.push({ name: 'Answer exists', pass: answer.length > 0, detail: answer ? 'present' : 'missing' });
    checks.push({
      name: 'Sources array exists',
      pass: Array.isArray(payload.sources),
      detail: Array.isArray(payload.sources) ? sources.length + ' source(s)' : 'missing'
    });

    const invalidCitations = [...answer.matchAll(/\\[Chunk\\s+(\\d+)\\]/g)]
      .map(match => Number(match[1]))
      .filter(id => !sourceIds.has(id));
    checks.push({
      name: 'Citations refer to returned sources',
      pass: invalidCitations.length === 0,
      detail: invalidCitations.length ? 'invalid chunk IDs: ' + invalidCitations.join(', ') : 'valid'
    });

    const missingChunks = (test.expectedSourceChunks || []).filter(id => !sourceIds.has(id));
    checks.push({
      name: 'Expected source chunks retrieved',
      pass: missingChunks.length === 0,
      detail: missingChunks.length ? 'missing: ' + missingChunks.join(', ') : 'all expected chunks found'
    });

    const lowerAnswer = answer.toLowerCase();
    const missingText = (test.requiredAnswerText || []).filter(text => !lowerAnswer.includes(text.toLowerCase()));
    checks.push({
      name: 'Required answer terms',
      pass: missingText.length === 0,
      detail: missingText.length ? 'missing: ' + missingText.join(', ') : 'all present'
    });

    const refusal = lowerAnswer.includes("couldn't find enough information");
    checks.push({
      name: test.expectRefusal ? 'Out-of-scope refusal' : 'No unexpected refusal',
      pass: test.expectRefusal ? refusal : !refusal,
      detail: refusal ? 'refusal detected' : 'no refusal detected'
    });

  } catch (error) {
    checks.push({ name: 'Request completed', pass: false, detail: error.message });
  }

  results.push({
    id: test.id,
    question: test.question,
    pass: checks.every(check => check.pass),
    checks,
    response: payload || null
  });

  const status = results.at(-1).pass ? 'PASS' : 'FAIL';
  console.log('[' + status + '] ' + test.id);
  for (const check of checks) {
    console.log('  ' + (check.pass ? '✓' : '✗') + ' ' + check.name + ': ' + check.detail);
  }
}

const passed = results.filter(result => result.pass).length;
const report = {
  generatedAt: new Date().toISOString(),
  apiUrl,
  summary: { total: results.length, passed, failed: results.length - passed },
  results
};

const reportPath = path.join(here, 'rag-test-report.json');
fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
console.log('\\nSummary: ' + passed + '/' + results.length + ' passed');
console.log('Report saved to: ' + reportPath);

if (passed !== results.length) process.exitCode = 1;
