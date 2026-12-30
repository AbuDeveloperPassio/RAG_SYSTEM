import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pipeline } from '@huggingface/transformers';
import readline from 'node:readline/promises';

const MODEL = 'Xenova/all-MiniLM-L6-v2';
const inputFile = path.resolve('extracted', 'Steps_to_Mastery_English_Grammar_embeddings.json');

console.log('Loading embeddings...');
const chunks = JSON.parse(await readFile(inputFile, 'utf8'));
console.log('Available chunks:', chunks.length);
console.log('Loading embedding model...');

const embedder = await pipeline('feature-extraction', MODEL);

async function toNumbers(texts) {
  const output = await embedder(texts, { pooling: 'mean', normalize: true });
  return output.tolist();
}

function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function tokenize(text) {
  return text.toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .map(word => {
      if (word.length > 4 && word.endsWith('ies')) return word.slice(0, -3) + 'y';
      if (word.length > 3 && word.endsWith('s')) return word.slice(0, -1);
      return word;
    });
}

const stopWords = new Set([
  'what', 'are', 'the', 'how', 'does', 'is', 'a', 'an', 'from',
  'or', 'in', 'of', 'to', 'and', 'explain', 'this', 'that', 'be',
  'they', 'it', 'can', 'some', 'many', 'much', 'various'
]);

function getQueryWords(question) {
  return [...new Set(tokenize(question).filter(
    word => word.length > 2 && !stopWords.has(word)
  ))];
}

function keywordScore(question, content) {
  const queryWords = getQueryWords(question);
  const contentWords = new Set(tokenize(content));
  if (!queryWords.length) return 0;
  return queryWords.filter(word => contentWords.has(word)).length / queryWords.length;
}

function calculateIDF() {
  const documentFrequency = new Map();
  for (const chunk of chunks) {
    for (const word of new Set(tokenize(chunk.content))) {
      documentFrequency.set(word, (documentFrequency.get(word) || 0) + 1);
    }
  }
  return documentFrequency;
}

const documentFrequency = calculateIDF();

function weightedKeywordScore(question, content) {
  const queryWords = getQueryWords(question);
  const contentWords = new Set(tokenize(content));
  if (!queryWords.length) return 0;

  let totalWeight = 0;
  let matchedWeight = 0;

  for (const word of queryWords) {
    const frequency = documentFrequency.get(word) || 0;
    const weight = Math.log(1 + chunks.length / (1 + frequency));
    totalWeight += weight;
    if (contentWords.has(word)) matchedWeight += weight;
  }

  return totalWeight > 0 ? matchedWeight / totalWeight : 0;
}

function contentHasContentsPattern(content) {
  return /Section\s+Pages/i.test(content) ||
    /PART II.*WORDS AND PHRASES/i.test(content) ||
    /Key to Exercises/i.test(content);
}

const topics = [
  { name: 'noun', pattern: /\bnouns?\b/i },
  { name: 'adjective', pattern: /\badjectives?\b/i },
  { name: 'verb', pattern: /\bverbs?\b/i },
  { name: 'adverb', pattern: /\badverbs?\b/i },
  { name: 'pronoun', pattern: /\bpronouns?\b/i },
  { name: 'article', pattern: /\barticles?\b/i },
  { name: 'preposition', pattern: /\bprepositions?\b/i },
  { name: 'conjunction', pattern: /\bconjunctions?\b/i }
];

const formationEvidence = {
  noun: {
    heading: /formation\s+of\s+nouns?|nouns?\s+formation/i,
    explanation: /\bnouns?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\bfrom\s+adjectives?,\s*verbs?\s+or\s+other\s+nouns?\b/i
  },
  adjective: {
    heading: /formation\s+of\s+adjectives?|adjectives?\s+formation/i,
    explanation: /\badjectives?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\badjectives?\s+are\s+formed\s+from\b/i
  },
  verb: {
    heading: /formation\s+of\s+verbs?|verbs?\s+formation/i,
    explanation: /\bverbs?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\bverbs?\s+are\s+formed\s+from\b/i
  },
  adverb: {
    heading: /formation\s+of\s+adverbs?|adverbs?\s+formation/i,
    explanation: /\badverbs?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\badverbs?\s+are\s+formed\s+from\b/i
  },
  pronoun: {
    heading: /formation\s+of\s+pronouns?|pronouns?\s+formation/i,
    explanation: /\bpronouns?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\bpronouns?\s+are\s+formed\s+from\b/i
  },
  article: {
    heading: /formation\s+of\s+articles?|articles?\s+formation/i,
    explanation: /\barticles?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\barticles?\s+are\s+formed\s+from\b/i
  },
  preposition: {
    heading: /formation\s+of\s+prepositions?|prepositions?\s+formation/i,
    explanation: /\bprepositions?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\bprepositions?\s+are\s+formed\s+from\b/i
  },
  conjunction: {
    heading: /formation\s+of\s+conjunctions?|conjunctions?\s+formation/i,
    explanation: /\bconjunctions?\s+(?:are|may be)\s+formed\b/i,
    sourceDetails: /\bconjunctions?\s+are\s+formed\s+from\b/i
  }
};

function detectTopic(question) {
  return topics.find(topic => topic.pattern.test(question));
}

function isFormationQuestion(question) {
  return /\bformation\b|\bformed\b|\bforming\b|\bform\b/i.test(question);
}

function topicScore(question, content) {
  const topic = detectTopic(question);
  if (!topic) return 0;

  const text = content.toLowerCase().replace(/\s+/g, ' ');

  if (isFormationQuestion(question)) {
    const evidence = formationEvidence[topic.name];
    if (!evidence) return 0;
    if (evidence.sourceDetails.test(text)) return 1.0;
    if (evidence.explanation.test(text)) return 0.65;
    if (evidence.heading.test(text)) return 0.25;
    return 0;
  }

  // Strongly prioritize the book's explicit definition of a pronoun.
  // This prevents nearby pronoun exercises and possessive-pronoun examples
  // from outranking the actual definition chunk.
  if (topic.name === 'pronoun' &&
      /\\bpronoun\\s+is\\s+used\\s+instead\\s+of\\s+(?:a\\s+)?noun\\b/i.test(text)) {
    return 1.0;
  }

  const definitionPatterns = {
    noun: /\bnouns?\b.{0,45}\b(?:is|are|means|called)\b/i,
    adjective: /\badjectives?\b.{0,45}\b(?:is|are|means|called)\b/i,
    verb: /\bverbs?\b.{0,45}\b(?:is|are|means|called)\b/i,
    adverb: /\badverbs?\b.{0,45}\b(?:is|are|means|called)\b/i,
    pronoun: /\bpronouns?\b.{0,45}\b(?:is|are|means|called)\b/i,
    article: /\barticles?\b.{0,45}\b(?:is|are|means|called)\b/i,
    preposition: /\bprepositions?\b.{0,45}\b(?:is|are|means|called)\b/i,
    conjunction: /\bconjunctions?\b.{0,45}\b(?:is|are|means|called)\b/i
  };

  if (definitionPatterns[topic.name]?.test(text)) return 0.55;
  return 0.05;
}

const input = readline.createInterface({ input: process.stdin, output: process.stdout });
console.log('\nImproved topic-aware hybrid search ready!');

while (true) {
  const question = await input.question('\nAsk a grammar question (type exit to quit): ');
  if (question.trim().toLowerCase() === 'exit') break;
  if (!question.trim()) continue;

  console.log('\nSearching...');
  const [questionVector] = await toNumbers([question]);

  const results = chunks.map(chunk => {
    const similarity = cosineSimilarity(questionVector, chunk.embedding);
    const keyword = keywordScore(question, chunk.content);
    const weightedKeyword = weightedKeywordScore(question, chunk.content);
    const topic = topicScore(question, chunk.content);
    const pronounDefinition =
      /\\bpronoun\\s+is\\s+used\\s+instead\\s+of\\s+(?:a\\s+)?noun\\b/i.test(chunk.content);
    const isContentsPage = contentHasContentsPattern(chunk.content);

    const score = similarity * 0.30 +
      keyword * 0.20 +
      weightedKeyword * 0.25 +
      topic * 0.25 +
      (pronounDefinition && /\\bpronoun\\b/i.test(question) ? 0.45 : 0) -
      (isContentsPage ? 0.35 : 0);

    return {
      id: chunk.id,
      content: chunk.content,
      similarity,
      keyword,
      weightedKeyword,
      topic,
      pronounDefinition,
      isContentsPage,
      score
    };
  });

  results.sort((a, b) => b.score - a.score);

  // Show adjacent chunks for the strongest match so split explanations stay together.
  const bestMatch = results[0];
  const bestIndex = chunks.findIndex(chunk => String(chunk.id) === String(bestMatch.id));
  if (bestIndex >= 0) {
    const start = Math.max(0, bestIndex - 1);
    const end = Math.min(chunks.length - 1, bestIndex + 1);
    console.log('\nBest match with neighbouring context:\n');
    for (let i = start; i <= end; i++) {
      console.log('--- Context chunk ' + chunks[i].id + ' ---');
      console.log(chunks[i].content);
    }
  }

  console.log('\nTop relevant grammar explanations:\n');

  results.slice(0, 5).forEach((result, index) => {
    console.log('--- Result ' + (index + 1) + ' ---');
    console.log('Chunk ID:', result.id);
    console.log(result.content);
    console.log('Combined score:', result.score.toFixed(4));
    console.log('Semantic:', result.similarity.toFixed(4));
    console.log('Keyword:', result.keyword.toFixed(4));
    console.log('Weighted keyword:', result.weightedKeyword.toFixed(4));
    console.log('Topic score:', result.topic.toFixed(4));
    console.log('Contents page:', result.isContentsPage);
  });
}

input.close();
console.log('\nSearch closed.');
