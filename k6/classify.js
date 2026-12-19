import { check, sleep } from 'k6';
import http from 'k6/http';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const MODE = __ENV.TEST_MODE || 'single';
const BURST_SIZE = Number(__ENV.BURST_SIZE || 8);
if (!['single', 'burst', 'load'].includes(MODE)) throw new Error('Unknown TEST_MODE');
if (!Number.isInteger(BURST_SIZE) || BURST_SIZE < 1) throw new Error('Invalid BURST_SIZE');
const comments = [
  'The article should include the actual costs and compare alternative solutions.',
  'I support this proposal because it will make our streets safer.',
  'Wonderful, another delayed train. Public transport is clearly flawless.',
  'Does anyone have a good recipe for chocolate cake?',
  'This is outrageous! I am sick of these useless politicians!',
  'A secret group controls every newspaper and tells journalists what to write.',
];
const labels = ['Constructive criticism', 'Agreement or support', 'Sarcasm or irony', 'Off-topic', 'Anger or rant', 'Conspiracy claims'];
const scenarios = MODE === 'load'
  ? { load: { executor: 'ramping-vus', startVUs: 1, stages: [
      { duration: '30s', target: 2 }, { duration: '60s', target: 4 },
      { duration: '60s', target: 8 }, { duration: '30s', target: 0 },
    ], gracefulRampDown: '120s', gracefulStop: '120s' } }
  : { [MODE]: { executor: 'shared-iterations', vus: 1, iterations: MODE === 'burst' ? 3 : 5, maxDuration: '10m' } };
export const options = {
  scenarios, setupTimeout: '10m', batch: BURST_SIZE, batchPerHost: BURST_SIZE,
  thresholds: { http_req_failed: ['rate<0.02'], checks: ['rate==1'] },
};
function request(i) {
  return { method: 'POST', url: `${BASE_URL}/classify`,
    body: JSON.stringify({ comment: comments[i % comments.length] }),
    params: { headers: { 'Content-Type': 'application/json' }, timeout: '300s', tags: { test_mode: MODE } } };
}
function validate(res) {
  let body;
  try { body = res.json(); } catch (_) { body = null; }
  return check(res, {
    'HTTP 200': r => r.status === 200,
    'valid classification': () => body !== null && typeof body.comment === 'string' && labels.includes(body.label)
      && typeof body.score === 'number' && body.score >= 0 && body.score <= 1,
  });
}
export function setup() {
  const req = request(0);
  req.params.tags = { phase: 'warmup' };
  if (!validate(http.post(req.url, req.body, req.params))) throw new Error('Classifier warmup failed');
  sleep(2);
}
export default function () {
  if (MODE === 'burst') {
    http.batch(Array.from({ length: BURST_SIZE }, (_, i) => request(i))).forEach(validate);
    sleep(2);
  } else {
    const req = request(__ITER + __VU);
    validate(http.post(req.url, req.body, req.params));
    sleep(MODE === 'single' ? 1 : 0.2);
  }
}
