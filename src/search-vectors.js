
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pipeline } from '@huggingface/transformers';
import readline from 'node:readline/promises';

const MODEL = 'Xenova/all-MiniLM-L6-v2';

const inputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_embeddings.json'
);

console.log('Loading embeddings...');

const chunks = JSON.parse(
  await readFile(inputFile, 'utf8')
);

console.log('Available chunks:', chunks.length);

console.log('Loading embedding model...');

const embedder = await pipeline(
  'feature-extraction',
  MODEL
);

async function toNumbers(texts) {
  const output = await embedder(texts, {
    pooling: 'mean',
    normalize: true
  });

  return output.tolist();
}

function cosineSimilarity(a, b) {
  let dot = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }

  return dot;
}

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .map(word => {
      if (word.length > 4 && word.endsWith('ies')) {
        return word.slice(0, -3) + 'y';
      }

      if (word.length > 3 && word.endsWith('s')) {
        return word.slice(0, -1);
      }

      return word;
    });
}

const stopWords = new Set([
  'what', 'are', 'the', 'how', 'does',
  'is', 'a', 'an', 'from', 'or', 'in',
  'of', 'to', 'and', 'explain', 'this',
  'that', 'be', 'they', 'it', 'can',
  'some', 'many', 'much', 'various'
]);

function getQueryWords(question) {
  return [...new Set(
    tokenize(question).filter(
      word => word.length > 2 && !stopWords.has(word)
    )
  )];
}

function keywordScore(question, content) {
  const queryWords = getQueryWords(question);
  const contentWords = new Set(tokenize(content));

  if (!queryWords.length) return 0;

  const matched = queryWords.filter(
    word => contentWords.has(word)
  );

  return matched.length / queryWords.length;
}

function calculateIDF() {
  const documentFrequency = new Map();

  for (const chunk of chunks) {
    const words = new Set(tokenize(chunk.content));

    for (const word of words) {
      documentFrequency.set(
        word,
        (documentFrequency.get(word) || 0) + 1
      );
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

    const weight = Math.log(
      1 + chunks.length / (1 + frequency)
    );

    totalWeight += weight;

    if (contentWords.has(word)) {
      matchedWeight += weight;
    }
  }

  return totalWeight > 0
    ? matchedWeight / totalWeight
    : 0;
}

// Detect table-of-contents chunks
function contentHasContentsPattern(content) {
  return (
    /Section\s+Pages/i.test(content) ||
    /PART II.*WORDS AND PHRASES/i.test(content) ||
    /Key to Exercises/i.test(content)
  );
}

// Detect grammar topic in the question
const topics = [
  {
    name: 'nouns',
    questionPattern: /\bnoun(s)?\b/i,
    contentPattern: /\bnoun(s)?\b/i
  },
  {
    name: 'adjectives',
    questionPattern: /\badjective(s)?\b/i,
    contentPattern: /\badjective(s)?\b/i
  },
  {
    name: 'verbs',
    questionPattern: /\bverb(s)?\b/i,
    contentPattern: /\bverb(s)?\b/i
  },
  {
    name: 'adverbs',
    questionPattern: /\badverb(s)?\b/i,
    contentPattern: /\badverb(s)?\b/i
  },
  {
    name: 'pronouns',
    questionPattern: /\bpronoun(s)?\b/i,
    contentPattern: /\bpronoun(s)?\b/i
  },
  {
    name: 'articles',
    questionPattern: /\barticle(s)?\b/i,
    contentPattern: /\barticle(s)?\b/i
  },
  {
    name: 'prepositions',
    questionPattern: /\bpreposition(s)?\b/i,
    contentPattern: /\bpreposition(s)?\b/i
  },
  {
    name: 'conjunctions',
    questionPattern: /\bconjunction(s)?\b/i,
    contentPattern: /\bconjunction(s)?\b/i
  }
];

function detectTopic(question) {
  return topics.find(topic =>
    topic.questionPattern.test(question)
  );
}

// Detect whether the question asks about formation
function isFormationQuestion(question) {
  return /\bformation\b|\bformed\b|\bforming\b|\bform(ed|ing)?\b/i.test(question);
}

// Topic and section relevance
function topicScore(question, content) {
  const topic = detectTopic(question);

  if (!topic) return 0;

  const hasTopic = topic.contentPattern.test(content);

  if (!hasTopic) return 0;

  let score = 0.3;

  if (isFormationQuestion(question)) {
    const formationPattern = new RegExp(
      `formation\\s+of\\s+${topic.name}|${topic.name}\\s+are\\s+formed|${topic.name}\\s+is\\s+formed|formed\\s+from`,
      'i'
    );

    if (formationPattern.test(content)) {
      score += 0.7;
    }
  }

  return score;
}

const input = readline.createInterface({
  input: process.stdin,
  output: process.stdout
});

console.log('\nTopic-aware hybrid search ready!');

while (true) {
  const question = await input.question(
    '\nAsk a grammar question (type exit to quit): '
  );

  if (question.trim().toLowerCase() === 'exit') break;
  if (!question.trim()) continue;

  console.log('\nSearching...');

  const [questionVector] = await toNumbers([question]);

  const results = chunks.map(chunk => {
    const similarity = cosineSimilarity(
      questionVector,
      chunk.embedding
    );

    const keyword = keywordScore(
      question,
      chunk.content
    );

    const weightedKeyword = weightedKeywordScore(
      question,
      chunk.content
    );

    const topic = topicScore(
      question,
      chunk.content
    );

    const isContentsPage = contentHasContentsPattern(
      chunk.content
    );

    const score =
      similarity * 0.30 +
      keyword * 0.20 +
      weightedKeyword * 0.25 +
      topic * 0.25 -
      (isContentsPage ? 0.35 : 0);

    return {
      id: chunk.id,
      content: chunk.content,
      similarity,
      keyword,
      weightedKeyword,
      topic,
      isContentsPage,
      score
    };
  });

  results.sort((a, b) => b.score - a.score);

  console.log('\nTop relevant grammar explanations:\n');

  results.slice(0, 5).forEach((result, index) => {
    console.log(`--- Result ${index + 1} ---`);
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
