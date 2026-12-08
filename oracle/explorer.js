// Interactive recency-model explorer. A line-for-line port of oracle/recency.py (RecencyModel.fit + predict),
// kept in a separate file so tests can run it under node and check it against the Python model.
// shows: [{songs: [...]}, ...] oldest first. history = shows[0..upto). Returns the predicted ordered setlist.
function roundHalfEven(x) {
  const f = Math.floor(x), d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}
function cmp(a, b) { return a < b ? -1 : a > b ? 1 : 0; }
function recencyPredict(shows, upto, decay) {
  const hist = shows.slice(0, upto), n = hist.length;
  const weights = hist.map((_, i) => Math.pow(decay, n - 1 - i));
  let total = 0; for (const w of weights) total += w;
  const played = {}, pos = {}, cnt = {};
  let lenSum = 0;
  hist.forEach((show) => {
    const len = show.songs.length; lenSum += len;
    show.songs.forEach((s, i) => { pos[s] = (pos[s] || 0) + i / Math.max(len - 1, 1); cnt[s] = (cnt[s] || 0) + 1; });
  });
  const prob = {};
  for (const s of Object.keys(cnt)) {
    let acc = 0;
    hist.forEach((show, i) => { if (show.songs.includes(s)) acc += weights[i]; });
    prob[s] = acc / total;
  }
  const length = roundHalfEven(lenSum / n);
  const chosen = Object.keys(prob).sort((a, b) => (prob[b] - prob[a]) || cmp(a, b)).slice(0, length);
  chosen.sort((a, b) => (pos[a] / cnt[a] - pos[b] / cnt[b]) || cmp(a, b));
  return { setlist: chosen, prob: prob };
}
if (typeof module !== "undefined") module.exports = { recencyPredict };
