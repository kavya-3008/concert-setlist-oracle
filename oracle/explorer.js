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
function recencyPredict(shows, upto, decay, length) {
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
  length = length || roundHalfEven(lenSum / n);
  const chosen = Object.keys(prob).sort((a, b) => (prob[b] - prob[a]) || cmp(a, b)).slice(0, length);
  chosen.sort((a, b) => (pos[a] / cnt[a] - pos[b] / cnt[b]) || cmp(a, b));
  return { setlist: chosen, prob: prob };
}
// Validate and normalise user-supplied tour JSON (text). Accepts [{date?, city?, songs:[...]}, ...] or {shows:[...]}.
// Mirrors oracle/data.py: shows are sorted by date when every show has one (stable otherwise). Throws Error with a readable message.
function parseTour(text) {
  let raw;
  try { raw = JSON.parse(text); } catch (e) { throw new Error("Not valid JSON: " + e.message); }
  if (raw && !Array.isArray(raw) && Array.isArray(raw.shows)) raw = raw.shows;
  if (!Array.isArray(raw)) throw new Error("Expected a list of shows: [{\"date\": ..., \"songs\": [...]}, ...]");
  const shows = raw.map((r, i) => {
    if (!r || !Array.isArray(r.songs)) throw new Error("Show " + (i + 1) + " has no \"songs\" list");
    const songs = r.songs.map((x) => {
      if (typeof x !== "string" || !x.trim()) throw new Error("Show " + (i + 1) + " has a song that is not a non-empty string");
      return x.trim();
    });
    if (!songs.length) throw new Error("Show " + (i + 1) + " has an empty setlist");
    return { date: r.date == null ? "" : String(r.date), city: r.city == null ? "" : String(r.city), songs: songs };
  });
  if (shows.length < 5) throw new Error("Need at least 5 shows (got " + shows.length + ")");
  if (shows.every((x) => x.date)) shows.sort((a, b) => cmp(a.date, b.date));
  return shows;
}
// Walk-forward backtest like oracle/evaluate.compare: predict each show from earlier ones, told the true length.
function backtestRecency(shows, decay, minHistory) {
  minHistory = minHistory === undefined ? 5 : minHistory;
  let sum = 0, k = 0;
  for (let i = minHistory; i < shows.length; i++) {
    const act = new Set(shows[i].songs);
    const pred = recencyPredict(shows, i, decay, shows[i].songs.length).setlist;
    sum += pred.filter((s) => act.has(s)).length / shows[i].songs.length; k++;
  }
  return k ? { overlap: sum / k, scored: k } : null;
}
if (typeof module !== "undefined") module.exports = { recencyPredict, parseTour, backtestRecency };
